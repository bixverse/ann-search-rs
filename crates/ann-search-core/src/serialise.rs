//! Saving indices to disk and loading them back in.
//!
//! An index is persisted as a *directory*, not a single file. The bincode
//! payload lands in `index.bin`; anything that cannot live inside that payload
//! (currently only the binary indices' memory-mapped re-ranking store) is
//! written alongside it by the [`IndexIo::stage_aux`] hook.
//!
//! Every file of a save is written under a temporary name and renamed into
//! place at the end, with `index.bin` last. That makes `index.bin` the commit
//! point: a save that dies half way leaves the previous bundle untouched, or,
//! if it dies during the renames themselves, leaves no `index.bin` at all. What
//! it never leaves is a directory that loads clean and answers wrongly.
//!
//! `index.bin` carries a small header ahead of the payload so that loading the
//! wrong file, the wrong index type, or the wrong float width fails loudly
//! instead of producing garbage. There is deliberately no checksum and no
//! compression: indices are large, and neither pays for itself here.

use bincode::config::{standard, Configuration};
use serde::{de::DeserializeOwned, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::prelude::*;
use crate::utils::staging::StagedFiles;

/////////////////
// Byte layout //
/////////////////

/// Magic bytes every `index.bin` opens with.
#[doc(hidden)]
pub const MAGIC: &[u8; 8] = b"ANNSRS\0\0";

/// Version of the on-disk format. Bump whenever a change stops an older file
/// from decoding correctly.
///
/// bincode is not self-describing, so this is the only thing standing between
/// an old file and a silently mis-decoded index. Reordering, removing or
/// retyping a field in any persisted struct needs a bump here; *appending* a
/// field is safe because the old file runs out of bytes and the decode errors.
/// Nothing checks this automatically.
#[doc(hidden)]
pub const FORMAT_VERSION: u32 = 7;

/// Name of the bincode payload inside an index directory.
#[doc(hidden)]
pub const INDEX_FILE: &str = "index.bin";

/// The one bincode configuration used for both directions.
///
/// Little-endian, variable-length integers, no decode limit. The varint
/// encoding is what makes the crate's pervasive `Vec<usize>` portable between
/// 32- and 64-bit targets, and it shrinks the id-heavy fields on the way: most
/// ids fit in three bytes rather than eight.
///
/// Nothing in the header describes this choice, so encoding and decoding must
/// read it from here rather than each naming a config of their own. A mismatch
/// would decode into silent garbage.
const CONFIG: Configuration = standard();

/// Write the `index.bin` header.
///
/// Layout, little-endian: 8 magic bytes, `u32` format version, one byte for the
/// float width, one byte for the length of the index-kind tag, then the tag
/// itself.
///
/// ### Params
///
/// * `writer` - Sink to write the header to
/// * `kind` - Index-kind tag, e.g. `"hnsw"`
/// * `float_width` - `size_of::<T>()` for the index's float type
///
/// ### Returns
///
/// `Ok(())`, or the underlying IO error.
#[doc(hidden)]
pub fn write_header<W>(
    writer: &mut W,
    kind: &str,
    float_width: usize,
) -> Result<(), AnnSearchErrors>
where
    W: Write,
{
    // One byte holds the tag length, so a longer tag would wrap and the reader
    // would compare a prefix and then decode from the wrong offset
    let kind_len = u8::try_from(kind.len()).map_err(|_| {
        AnnSearchErrors::EncodeError(format!(
            "index kind tag '{kind}' is {} bytes; the header allows 255",
            kind.len()
        ))
    })?;

    writer.write_all(MAGIC)?;
    writer.write_all(&FORMAT_VERSION.to_le_bytes())?;
    writer.write_all(&[float_width as u8, kind_len])?;
    writer.write_all(kind.as_bytes())?;

    Ok(())
}

/// Read and validate the `index.bin` header.
///
/// Checks the magic bytes, the format version, the index kind and the float
/// width, in that order, so the error names the first thing that is actually
/// wrong. Running out of bytes *before* the magic matched is a foreign file;
/// running out afterwards is one of ours, cut short.
///
/// ### Params
///
/// * `reader` - Source to read the header from
/// * `path` - Path being read, used only for the error message
/// * `kind` - Index-kind tag the caller expects
/// * `float_width` - `size_of::<T>()` the caller expects
///
/// ### Returns
///
/// `Ok(())` when the header matches, otherwise the specific mismatch.
fn read_header<R>(
    reader: &mut R,
    path: &Path,
    kind: &'static str,
    float_width: usize,
) -> Result<(), AnnSearchErrors>
where
    R: Read,
{
    let not_an_index = || AnnSearchErrors::NotAnIndexFile {
        path: path.display().to_string(),
    };
    let truncated = || AnnSearchErrors::TruncatedIndexFile {
        path: path.display().to_string(),
    };

    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic).map_err(|_| not_an_index())?;
    if &magic != MAGIC {
        return Err(not_an_index());
    }

    let mut version = [0u8; 4];
    reader.read_exact(&mut version).map_err(|_| truncated())?;
    let version = u32::from_le_bytes(version);
    if version != FORMAT_VERSION {
        return Err(AnnSearchErrors::UnsupportedFormatVersion {
            found: version,
            supported: FORMAT_VERSION,
        });
    }

    let mut tags = [0u8; 2];
    reader.read_exact(&mut tags).map_err(|_| truncated())?;

    let mut found_kind = vec![0u8; tags[1] as usize];
    reader
        .read_exact(&mut found_kind)
        .map_err(|_| truncated())?;
    let found_kind = String::from_utf8_lossy(&found_kind).into_owned();
    if found_kind != kind {
        return Err(AnnSearchErrors::IndexKindMismatch {
            expected: kind,
            found: found_kind,
        });
    }

    let found_width = tags[0] as usize;
    if found_width != float_width {
        return Err(AnnSearchErrors::FloatWidthMismatch {
            expected: float_width,
            found: found_width,
        });
    }

    Ok(())
}

/////////////
// IndexIo //
/////////////

/// Persist an index to a directory and read it back.
///
/// Implementors supply an element type and a [`IndexIo::KIND`] tag; the two
/// hooks [`IndexIo::stage_aux`] and [`IndexIo::load_aux`] default to doing
/// nothing and only the binary indices override them, to carry their on-disk
/// re-ranking store along.
///
/// ### Note
///
/// A saved directory is self-contained and can be moved. It is *not* portable
/// across format versions, and floats are stored at their native width, so an
/// index built over `f32` cannot be loaded as `f64`. Both are rejected by the
/// header rather than silently mis-decoded. `index.bin` itself is
/// little-endian, but the binary indices' store files are raw native-endian
/// dumps, so a bundle carrying one does not cross an endianness boundary.
pub trait IndexIo: Serialize + DeserializeOwned + Sized {
    /// Float type the index is built over. Recorded in the header as its width
    /// in bytes, so that an `f32` index cannot be loaded as an `f64` one.
    type Elem: AnnSearchFloat;

    /// Tag written into the header, used to reject a load of the wrong index
    /// type. Must be unique across the crate; `test_index_kinds_are_unique`
    /// guards that.
    const KIND: &'static str;

    /// Write state that does not live inside the bincode payload.
    ///
    /// Implementors write into `dir` under temporary names handed out by
    /// `staged` and must not touch the final paths themselves; the caller
    /// publishes everything together once `index.bin` is also on disk.
    ///
    /// ### Params
    ///
    /// * `dir` - Directory the index is being saved into
    /// * `staged` - Staging set the auxiliary files are added to
    ///
    /// ### Returns
    ///
    /// `Ok(())`. The default implementation does nothing.
    fn stage_aux(&self, dir: &Path, staged: &mut StagedFiles) -> Result<(), AnnSearchErrors> {
        let _ = (dir, staged);
        Ok(())
    }

    /// Re-attach state that the bincode payload skipped.
    ///
    /// Runs immediately after decoding, before the index is handed back.
    ///
    /// ### Params
    ///
    /// * `dir` - Directory the index is being loaded from
    ///
    /// ### Returns
    ///
    /// `Ok(())`. The default implementation does nothing.
    fn load_aux(&mut self, dir: &Path) -> Result<(), AnnSearchErrors> {
        let _ = dir;
        Ok(())
    }

    /// Save the index into `dir`, creating it if needed.
    ///
    /// Everything is written under temporary names first and renamed into place
    /// at the end, `index.bin` last. A failure before that point leaves the
    /// directory exactly as it was.
    ///
    /// ### Note
    ///
    /// Only `index.bin` and, where there is one, the index's own store files
    /// are written. Store files left by a previous save of a *different* index
    /// are not removed: they may belong to a live index mapped elsewhere, and
    /// deleting a dataset is worse than orphaning one. A directory is only
    /// guaranteed self-contained, not free of leftovers.
    ///
    /// ### Params
    ///
    /// * `dir` - Target directory. An index already saved there is overwritten.
    ///
    /// ### Returns
    ///
    /// `Ok(())`, or an IO / encoding error.
    fn save_index(&self, dir: impl AsRef<Path>) -> Result<(), AnnSearchErrors> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)?;

        let mut aux = StagedFiles::new();
        self.stage_aux(dir, &mut aux)?;

        let index_path = dir.join(INDEX_FILE);
        let mut payload = StagedFiles::new();
        let tmp = payload.stage(&index_path);

        let mut writer = BufWriter::new(File::create(&tmp)?);
        write_header(&mut writer, Self::KIND, size_of::<Self::Elem>())?;
        bincode::serde::encode_into_std_write(self, &mut writer, CONFIG)
            .map_err(|e| AnnSearchErrors::EncodeError(e.to_string()))?;

        // BufWriter flushes on Drop but swallows the error; surface it instead
        writer
            .into_inner()
            .map_err(|e| AnnSearchErrors::IoError(e.into_error()))?;

        // The aux files and `index.bin` have to become visible together. An old
        // `index.bin` next to a new store loads clean and re-ranks against the
        // wrong vectors, so the old one goes first: a rename that fails now
        // leaves a directory with no `index.bin`, which is loud
        if !aux.is_empty() {
            match std::fs::remove_file(&index_path) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
                _ => {}
            }
        }
        aux.commit()?;

        payload.commit()
    }

    /// Load an index previously written by [`IndexIo::save_index`].
    ///
    /// ### Params
    ///
    /// * `dir` - Directory holding `index.bin`
    ///
    /// ### Returns
    ///
    /// The reconstructed index, or the first header mismatch / IO / decoding
    /// error encountered.
    fn load_index(dir: impl AsRef<Path>) -> Result<Self, AnnSearchErrors> {
        let dir = dir.as_ref();
        let path = dir.join(INDEX_FILE);

        let mut reader = BufReader::new(File::open(&path)?);
        read_header(&mut reader, &path, Self::KIND, size_of::<Self::Elem>())?;

        let mut index: Self = bincode::serde::decode_from_std_read(&mut reader, CONFIG)
            .map_err(|e| AnnSearchErrors::DecodeError(e.to_string()))?;

        // bincode stops at the end of the payload and never looks further, so
        // without this a file with anything appended reads as intact
        let mut trailing = [0u8; 1];
        if reader.read(&mut trailing)? != 0 {
            return Err(AnnSearchErrors::TrailingBytes {
                path: path.display().to_string(),
            });
        }

        index.load_aux(dir)?;

        Ok(index)
    }
}

//////////////////////
// Saving & loading //
//////////////////////

/// Save an index to disk
///
/// The index is written into `dir` as a self-contained bundle: the payload
/// lands in `index.bin`, and the binary indices additionally copy their on-disk
/// re-ranking store alongside it. The directory is created if it does not
/// exist, and an index already saved there is overwritten.
///
/// ### Params
///
/// * `index` - The index to save
/// * `dir` - Target directory
///
/// ### Returns
///
/// `Ok(())`, or an IO / encoding error.
pub fn save_index<I>(index: &I, dir: impl AsRef<Path>) -> Result<(), AnnSearchErrors>
where
    I: IndexIo,
{
    index.save_index(dir)
}

/// Load an index from disk
///
/// Reads a directory written by [`save_index`]. The index type and the float
/// type must match what was saved; both are checked against the file header
/// before anything is decoded.
///
/// ### Params
///
/// * `dir` - Directory holding `index.bin`
///
/// ### Returns
///
/// The reconstructed index, or the first mismatch / IO / decoding error.
pub fn load_index<I>(dir: impl AsRef<Path>) -> Result<I, AnnSearchErrors>
where
    I: IndexIo,
{
    I::load_index(dir)
}
