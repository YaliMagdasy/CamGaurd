use std::fs;
use std::path::{Path, PathBuf};

use crate::catalog::{ModelSpec, MODEL_CATALOG};
use crate::MlError;

const ORT_VERSION: &str = "1.22.0";
#[cfg(target_os = "windows")]
const ORT_DML_VERSION: &str = "1.22.1";

#[cfg(target_os = "windows")]
const ORT_LIB_NAME: &str = "onnxruntime.dll";
#[cfg(target_os = "linux")]
const ORT_LIB_NAME: &str = "libonnxruntime.so";
#[cfg(not(any(target_os = "windows", target_os = "linux")))]
const ORT_LIB_NAME: &str = "libonnxruntime.dylib";

#[cfg(target_os = "windows")]
const ORT_WIN_DML_URL: &str =
    "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.22.1/microsoft.ml.onnxruntime.directml.1.22.1.nupkg";
#[cfg(target_os = "windows")]
const DIRECTML_VERSION: &str = "1.15.4";
#[cfg(target_os = "windows")]
const DIRECTML_NUPKG_URL: &str =
    "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg";
#[cfg(target_os = "windows")]
const DIRECTML_LIB_NAME: &str = "DirectML.dll";
#[cfg(target_os = "linux")]
const ORT_LINUX_URL: &str =
    "https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-x64-1.22.0.tgz";

/// Look for a modern `DirectML.dll` (1.15.x, >5 MB) in `dir` or next to the executable.
#[cfg(target_os = "windows")]
pub fn find_existing_directml(dir: &Path) -> Option<PathBuf> {
    let is_valid = |p: &Path| {
        fs::metadata(p)
            .map(|m| m.is_file() && m.len() > 5_000_000)
            .unwrap_or(false)
    };
    let in_dir = dir.join(DIRECTML_LIB_NAME);
    if is_valid(&in_dir) {
        return Some(in_dir);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let beside_exe = exe_dir.join(DIRECTML_LIB_NAME);
            if is_valid(&beside_exe) {
                return Some(beside_exe);
            }
        }
    }
    None
}

/// Ensure modern `DirectML.dll` (1.15.4) exists locally by extracting only `bin/x64-win/DirectML.dll`
/// (~9.3 MB compressed) from Microsoft's NuGet package using HTTP Range requests.
#[cfg(target_os = "windows")]
pub fn ensure_directml(dir: &Path) -> Result<PathBuf, MlError> {
    if let Some(existing) = find_existing_directml(dir) {
        return Ok(existing);
    }
    #[cfg(feature = "downloader")]
    {
        fs::create_dir_all(dir)?;
        tracing::info!(
            version = DIRECTML_VERSION,
            url = DIRECTML_NUPKG_URL,
            "Downloading DirectML.dll via HTTP Range"
        );
        let bytes = download_zip_entry_range(DIRECTML_NUPKG_URL, "bin/x64-win/DirectML.dll")?;
        let out_path = dir.join(DIRECTML_LIB_NAME);
        write_atomic(&out_path, &bytes)?;
        tracing::info!(
            path = %out_path.display(),
            bytes = bytes.len(),
            "DirectML.dll ready"
        );
        Ok(out_path)
    }
    #[cfg(not(feature = "downloader"))]
    {
        let _ = (DIRECTML_VERSION, DIRECTML_NUPKG_URL);
        Err(MlError::NotImplemented("downloader feature is disabled"))
    }
}

/// Check whether a Windows `onnxruntime.dll` exports the DirectML execution provider API.
#[cfg(target_os = "windows")]
pub fn dll_supports_directml(path: &Path) -> bool {
    const MARKER: &[u8] = b"OrtSessionOptionsAppendExecutionProvider_DML";
    fs::read(path)
        .map(|bytes| bytes.windows(MARKER.len()).any(|w| w == MARKER))
        .unwrap_or(false)
}

/// Look for an existing real ONNX Runtime shared library in `dir` or next to the executable.
///
/// Rejects tiny placeholder stubs (e.g., Windows `System32\onnxruntime.dll` is ~2.8 KB) by
/// requiring a file size > 1 MB.
pub fn find_existing_onnxruntime(dir: &Path) -> Option<PathBuf> {
    let in_dir = dir.join(ORT_LIB_NAME);
    if is_valid_ort_lib(&in_dir) {
        return Some(in_dir);
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let beside_exe = exe_dir.join(ORT_LIB_NAME);
            if is_valid_ort_lib(&beside_exe) {
                return Some(beside_exe);
            }
        }
    }

    None
}

fn is_valid_ort_lib(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 1_000_000)
        .unwrap_or(false)
}

/// Ensure the ONNX Runtime shared library exists locally, downloading Microsoft's official
/// release archive into `dir` if missing (or upgrading CPU-only Windows DLL to DirectML).
pub fn ensure_onnxruntime(dir: &Path) -> Result<PathBuf, MlError> {
    let existing = find_existing_onnxruntime(dir);
    if let Some(ref path) = existing {
        #[cfg(target_os = "windows")]
        {
            if dll_supports_directml(path) {
                return Ok(path.clone());
            }
            tracing::info!(
                path = %path.display(),
                "Existing onnxruntime.dll lacks DirectML; attempting upgrade"
            );
        }
        #[cfg(not(target_os = "windows"))]
        {
            return Ok(path.clone());
        }
    }

    #[cfg(feature = "downloader")]
    {
        fs::create_dir_all(dir)?;

        #[cfg(target_os = "windows")]
        {
            let _ = ORT_VERSION;
            tracing::info!(
                version = ORT_DML_VERSION,
                url = ORT_WIN_DML_URL,
                "Downloading ONNX Runtime (DirectML)"
            );
            let download_res = (|| -> Result<PathBuf, MlError> {
                let mut resp = ureq::get(ORT_WIN_DML_URL)
                    .call()
                    .map_err(|e| MlError::Download(format!("onnxruntime-directml: {e}")))?;
                let zip_bytes = resp
                    .body_mut()
                    .with_config()
                    .limit(128 * 1024 * 1024)
                    .read_to_vec()
                    .map_err(|e| MlError::Download(format!("onnxruntime-directml: {e}")))?;

                let dll_bytes =
                    extract_zip_entry(&zip_bytes, "runtimes/win-x64/native/onnxruntime.dll")?
                        .ok_or_else(|| {
                            MlError::Download(
                                "runtimes/win-x64/native/onnxruntime.dll missing from archive"
                                    .to_owned(),
                            )
                        })?;
                let out_path = dir.join(ORT_LIB_NAME);
                write_atomic(&out_path, &dll_bytes)?;

                if let Ok(Some(shared_bytes)) = extract_zip_entry(
                    &zip_bytes,
                    "runtimes/win-x64/native/onnxruntime_providers_shared.dll",
                ) {
                    let _ = write_atomic(
                        &dir.join("onnxruntime_providers_shared.dll"),
                        &shared_bytes,
                    );
                }

                tracing::info!(path = %out_path.display(), "ONNX Runtime (DirectML) ready");
                Ok(out_path)
            })();

            return match download_res {
                Ok(p) => Ok(p),
                Err(err) => {
                    if let Some(fallback) = existing {
                        tracing::warn!(
                            error = %err,
                            fallback = %fallback.display(),
                            "DirectML upgrade failed; falling back to existing CPU-only onnxruntime.dll"
                        );
                        Ok(fallback)
                    } else {
                        Err(err)
                    }
                }
            };
        }

        #[cfg(target_os = "linux")]
        {
            tracing::info!(
                version = ORT_VERSION,
                url = ORT_LINUX_URL,
                "Downloading ONNX Runtime"
            );
            let mut resp = ureq::get(ORT_LINUX_URL)
                .call()
                .map_err(|e| MlError::Download(format!("onnxruntime: {e}")))?;
            let tgz_bytes = resp
                .body_mut()
                .with_config()
                .limit(128 * 1024 * 1024)
                .read_to_vec()
                .map_err(|e| MlError::Download(format!("onnxruntime: {e}")))?;

            let target_suffix = format!("/lib/libonnxruntime.so.{ORT_VERSION}");
            let so_bytes = extract_tgz_entry(&tgz_bytes, &target_suffix, "/lib/libonnxruntime.so")?
                .ok_or_else(|| {
                    MlError::Download("libonnxruntime.so missing from archive".to_owned())
                })?;

            let out_path = dir.join(ORT_LIB_NAME);
            write_atomic(&out_path, &so_bytes)?;
            tracing::info!(path = %out_path.display(), "ONNX Runtime ready");
            Ok(out_path)
        }

        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = ORT_VERSION;
            Err(MlError::NotImplemented(
                "ONNX Runtime auto-download only supports Windows x64 and Linux x64",
            ))
        }
    }

    #[cfg(not(feature = "downloader"))]
    {
        let _ = ORT_VERSION;
        if let Some(fallback) = existing {
            return Ok(fallback);
        }
        Err(MlError::NotImplemented("downloader feature is disabled"))
    }
}

/// Ensure the requested model exists under `dir`, downloading it if missing.
pub fn ensure_model(dir: &Path, spec: &ModelSpec) -> Result<PathBuf, MlError> {
    let dest = dir.join(spec.filename);
    if let Ok(meta) = fs::metadata(&dest) {
        if meta.is_file() && meta.len() > 1024 {
            return Ok(dest);
        }
    }

    #[cfg(feature = "downloader")]
    {
        fs::create_dir_all(dir)?;
        tracing::info!(model = spec.id, url = spec.url, "Downloading ONNX model");
        let mut resp = ureq::get(spec.url)
            .call()
            .map_err(|e| MlError::Download(format!("{}: {e}", spec.id)))?;
        let bytes = resp
            .body_mut()
            .with_config()
            .limit(64 * 1024 * 1024)
            .read_to_vec()
            .map_err(|e| MlError::Download(format!("{}: {e}", spec.id)))?;

        if bytes.len() <= 1024 {
            return Err(MlError::Download(format!(
                "{}: downloaded payload unexpectedly small ({} bytes)",
                spec.id,
                bytes.len()
            )));
        }

        if let Some(expected_hex) = spec.sha256 {
            use sha2::{Digest, Sha256};
            let digest = Sha256::digest(&bytes);
            let actual_hex = digest
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>();
            if !actual_hex.eq_ignore_ascii_case(expected_hex) {
                return Err(MlError::Download(format!(
                    "{}: SHA-256 mismatch (expected {expected_hex}, got {actual_hex})",
                    spec.id
                )));
            }
        }

        write_atomic(&dest, &bytes)?;
        tracing::info!(
            model = spec.id,
            bytes = bytes.len(),
            path = %dest.display(),
            "ONNX model downloaded"
        );
        Ok(dest)
    }

    #[cfg(not(feature = "downloader"))]
    {
        let _ = spec;
        Err(MlError::NotImplemented("downloader feature is disabled"))
    }
}

/// Ensure the YuNet face & 5-keypoint detector model is cached under `dir`.
pub fn ensure_yunet(dir: &Path) -> Result<PathBuf, MlError> {
    let spec = MODEL_CATALOG
        .iter()
        .find(|m| m.id == "yunet_face_det")
        .ok_or_else(|| MlError::ModelNotFound("yunet_face_det missing from catalog".to_owned()))?;
    ensure_model(dir, spec)
}

#[cfg(feature = "downloader")]
fn write_atomic(dest: &Path, bytes: &[u8]) -> Result<(), MlError> {
    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("asset.bin");
    let tmp = dest.with_file_name(format!("{file_name}.tmp"));
    fs::write(&tmp, bytes)?;
    if let Err(rename_err) = fs::rename(&tmp, dest) {
        #[cfg(target_os = "windows")]
        {
            if let Err(copy_err) = fs::copy(&tmp, dest) {
                let _ = fs::remove_file(&tmp);
                return Err(MlError::Io(copy_err));
            }
            let _ = fs::remove_file(&tmp);
            let _ = rename_err;
            return Ok(());
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = fs::remove_file(&tmp);
            return Err(MlError::Io(rename_err));
        }
    }
    Ok(())
}

#[cfg(any(feature = "downloader", test))]
fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, MlError> {
    let slice: [u8; 2] = buf
        .get(off..off + 2)
        .ok_or_else(|| MlError::Download("truncated zip header".to_owned()))?
        .try_into()
        .map_err(|_| MlError::Download("truncated zip header".to_owned()))?;
    Ok(u16::from_le_bytes(slice))
}

#[cfg(any(feature = "downloader", test))]
fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, MlError> {
    let slice: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or_else(|| MlError::Download("truncated zip header".to_owned()))?
        .try_into()
        .map_err(|_| MlError::Download("truncated zip header".to_owned()))?;
    Ok(u32::from_le_bytes(slice))
}

#[cfg(any(all(feature = "downloader", target_os = "windows"), test))]
struct ZipEntryLoc {
    method: u16,
    comp_size: u64,
    uncomp_size: usize,
    local_off: u64,
}

#[cfg(any(all(feature = "downloader", target_os = "windows"), test))]
fn parse_zip_eocd(tail: &[u8]) -> Result<(u64, u64), MlError> {
    if tail.len() < 22 {
        return Err(MlError::Download("invalid zip tail".to_owned()));
    }
    let mut eocd_pos = None;
    for pos in (0..=tail.len() - 22).rev() {
        if tail[pos..pos + 4] == [0x50, 0x4b, 0x05, 0x06] {
            eocd_pos = Some(pos);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| MlError::Download("zip EOCD not found".to_owned()))?;
    let cd_size = read_u32_le(tail, eocd + 12)? as u64;
    let cd_offset = read_u32_le(tail, eocd + 16)? as u64;
    Ok((cd_offset, cd_size))
}

#[cfg(any(all(feature = "downloader", target_os = "windows"), test))]
fn find_cd_entry(cd: &[u8], target_entry: &str) -> Result<Option<ZipEntryLoc>, MlError> {
    let mut cur = 0usize;
    while cur < cd.len() {
        if cd.get(cur..cur + 4) != Some(&[0x50, 0x4b, 0x01, 0x02]) {
            break;
        }
        let method = read_u16_le(cd, cur + 10)?;
        let comp_size = read_u32_le(cd, cur + 20)? as u64;
        let uncomp_size = read_u32_le(cd, cur + 24)? as usize;
        let name_len = read_u16_le(cd, cur + 28)? as usize;
        let extra_len = read_u16_le(cd, cur + 30)? as usize;
        let comment_len = read_u16_le(cd, cur + 32)? as usize;
        let local_off = read_u32_le(cd, cur + 42)? as u64;
        let name_bytes = cd
            .get(cur + 46..cur + 46 + name_len)
            .ok_or_else(|| MlError::Download("truncated zip central directory name".to_owned()))?;
        let name = std::str::from_utf8(name_bytes).unwrap_or("");
        if name == target_entry || name.ends_with(target_entry) {
            return Ok(Some(ZipEntryLoc {
                method,
                comp_size,
                uncomp_size,
                local_off,
            }));
        }
        cur += 46 + name_len + extra_len + comment_len;
    }
    Ok(None)
}

#[cfg(all(feature = "downloader", target_os = "windows"))]
fn download_zip_entry_range(url: &str, target_entry: &str) -> Result<Vec<u8>, MlError> {
    use std::io::Read;

    let head = ureq::head(url)
        .call()
        .map_err(|e| MlError::Download(format!("HEAD {url}: {e}")))?;
    let total: u64 = head
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| MlError::Download("missing Content-Length on remote archive".to_owned()))?;
    if total < 22 {
        return Err(MlError::Download("remote archive too small".to_owned()));
    }

    let tail_start = total.saturating_sub(65_557);
    let tail = fetch_range(url, tail_start, total - 1, 128 * 1024)?;
    let (cd_offset, cd_size) = parse_zip_eocd(&tail)?;
    if cd_size == 0 || cd_size > 4 * 1024 * 1024 {
        return Err(MlError::Download(format!("unexpected zip CD size {cd_size}")));
    }

    let cd = fetch_range(url, cd_offset, cd_offset + cd_size - 1, 4 * 1024 * 1024)?;
    let entry = find_cd_entry(&cd, target_entry)?
        .ok_or_else(|| MlError::Download(format!("'{target_entry}' missing from archive")))?;

    let lh = fetch_range(url, entry.local_off, entry.local_off + 29, 1024)?;
    if lh.get(0..4) != Some(&[0x50, 0x4b, 0x03, 0x04]) {
        return Err(MlError::Download("corrupt zip local header".to_owned()));
    }
    let lh_name_len = read_u16_le(&lh, 26)? as u64;
    let lh_extra_len = read_u16_le(&lh, 28)? as u64;
    let data_start = entry.local_off + 30 + lh_name_len + lh_extra_len;
    let comp_data = fetch_range(
        url,
        data_start,
        data_start + entry.comp_size - 1,
        32 * 1024 * 1024,
    )?;

    match entry.method {
        0 => Ok(comp_data),
        8 => {
            let mut dec = flate2::read::DeflateDecoder::new(comp_data.as_slice());
            let mut out = Vec::with_capacity(entry.uncomp_size);
            dec.read_to_end(&mut out)
                .map_err(|e| MlError::Download(format!("zip deflate error: {e}")))?;
            Ok(out)
        }
        other => Err(MlError::Download(format!(
            "unsupported zip compression method {other}"
        ))),
    }
}

#[cfg(all(feature = "downloader", target_os = "windows"))]
fn fetch_range(url: &str, start: u64, end: u64, limit: u64) -> Result<Vec<u8>, MlError> {
    let range = format!("bytes={start}-{end}");
    let mut resp = ureq::get(url)
        .header("Range", &range)
        .call()
        .map_err(|e| MlError::Download(format!("GET {range}: {e}")))?;
    if resp.status().as_u16() != 206 {
        return Err(MlError::Download(format!(
            "server did not honor HTTP Range ({range}): HTTP {}",
            resp.status().as_u16()
        )));
    }
    resp.body_mut()
        .with_config()
        .limit(limit)
        .read_to_vec()
        .map_err(|e| MlError::Download(format!("range read ({range}): {e}")))
}

/// Extract a single file from an in-memory ZIP archive matching `suffix` (Stored=0 or Deflate=8).
#[cfg(any(feature = "downloader", test))]
pub(crate) fn extract_zip_entry(zip: &[u8], suffix: &str) -> Result<Option<Vec<u8>>, MlError> {
    use std::io::Read;

    if zip.len() < 22 {
        return Err(MlError::Download("invalid zip archive".to_owned()));
    }

    let min_pos = zip.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    for pos in (min_pos..=zip.len() - 22).rev() {
        if zip[pos..pos + 4] == [0x50, 0x4b, 0x05, 0x06] {
            eocd_pos = Some(pos);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| MlError::Download("zip EOCD not found".to_owned()))?;
    let total_entries = read_u16_le(zip, eocd + 10)? as usize;
    let cd_offset = read_u32_le(zip, eocd + 16)? as usize;

    let mut cur = cd_offset;
    for _ in 0..total_entries {
        if zip.get(cur..cur + 4) != Some(&[0x50, 0x4b, 0x01, 0x02]) {
            return Err(MlError::Download("corrupt zip central directory".to_owned()));
        }
        let method = read_u16_le(zip, cur + 10)?;
        let comp_size = read_u32_le(zip, cur + 20)? as usize;
        let uncomp_size = read_u32_le(zip, cur + 24)? as usize;
        let name_len = read_u16_le(zip, cur + 28)? as usize;
        let extra_len = read_u16_le(zip, cur + 30)? as usize;
        let comment_len = read_u16_le(zip, cur + 32)? as usize;
        let local_off = read_u32_le(zip, cur + 42)? as usize;

        let name_bytes = zip
            .get(cur + 46..cur + 46 + name_len)
            .ok_or_else(|| MlError::Download("truncated zip entry name".to_owned()))?;
        let name = std::str::from_utf8(name_bytes).unwrap_or("");
        let normalized_suffix = suffix.trim_start_matches('/');

        if name.ends_with(suffix) || name == normalized_suffix {
            if zip.get(local_off..local_off + 4) != Some(&[0x50, 0x4b, 0x03, 0x04]) {
                return Err(MlError::Download("corrupt zip local header".to_owned()));
            }
            let lh_name_len = read_u16_le(zip, local_off + 26)? as usize;
            let lh_extra_len = read_u16_le(zip, local_off + 28)? as usize;
            let data_start = local_off + 30 + lh_name_len + lh_extra_len;
            let comp_data = zip
                .get(data_start..data_start + comp_size)
                .ok_or_else(|| MlError::Download("truncated zip entry payload".to_owned()))?;

            return match method {
                0 => Ok(Some(comp_data.to_vec())),
                8 => {
                    let mut dec = flate2::read::DeflateDecoder::new(comp_data);
                    let mut out = Vec::with_capacity(uncomp_size);
                    dec.read_to_end(&mut out)
                        .map_err(|e| MlError::Download(format!("zip deflate error: {e}")))?;
                    Ok(Some(out))
                }
                other => Err(MlError::Download(format!(
                    "unsupported zip compression method {other}"
                ))),
            };
        }

        cur += 46 + name_len + extra_len + comment_len;
    }

    Ok(None)
}

#[cfg(all(feature = "downloader", target_os = "linux"))]
fn extract_tgz_entry(
    tgz: &[u8],
    primary_suffix: &str,
    fallback_suffix: &str,
) -> Result<Option<Vec<u8>>, MlError> {
    use std::io::Read;

    let mut gz = flate2::read::GzDecoder::new(tgz);
    let mut header = [0u8; 512];
    loop {
        match gz.read_exact(&mut header) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(MlError::Io(e)),
        }
        if header.iter().all(|&b| b == 0) {
            break;
        }
        let name_end = header[..100].iter().position(|&b| b == 0).unwrap_or(100);
        let name_part = std::str::from_utf8(&header[..name_end]).unwrap_or("");
        let prefix_end = header[345..500]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(155);
        let prefix_part = std::str::from_utf8(&header[345..345 + prefix_end]).unwrap_or("");
        let full_name = if prefix_part.is_empty() {
            name_part.to_owned()
        } else {
            format!("{prefix_part}/{name_part}")
        };

        let size_str = std::str::from_utf8(&header[124..136])
            .unwrap_or("0")
            .trim_matches(|c: char| c == '\0' || c == ' ');
        let size = usize::from_str_radix(size_str, 8).unwrap_or(0);
        let typeflag = header[156];
        let is_regular = typeflag == b'0' || typeflag == 0;

        let mut payload = vec![0u8; size];
        if size > 0 {
            gz.read_exact(&mut payload)?;
        }
        let pad = (512 - (size % 512)) % 512;
        if pad > 0 {
            let mut skip = [0u8; 512];
            gz.read_exact(&mut skip[..pad])?;
        }

        if is_regular
            && (full_name.ends_with(primary_suffix) || full_name.ends_with(fallback_suffix))
        {
            return Ok(Some(payload));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_single_file_zip(name: &str, payload: &[u8], deflate: bool) -> Vec<u8> {
        use std::io::Write;

        let (method, comp_data) = if deflate {
            let mut enc =
                flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
            enc.write_all(payload).unwrap();
            (8u16, enc.finish().unwrap())
        } else {
            (0u16, payload.to_vec())
        };

        let mut zip = Vec::new();
        let name_b = name.as_bytes();
        // Local file header
        zip.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
        zip.extend_from_slice(&20u16.to_le_bytes()); // version
        zip.extend_from_slice(&0u16.to_le_bytes()); // flags
        zip.extend_from_slice(&method.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes()); // time
        zip.extend_from_slice(&0u16.to_le_bytes()); // date
        zip.extend_from_slice(&0u32.to_le_bytes()); // crc
        zip.extend_from_slice(&(comp_data.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes()); // extra len
        zip.extend_from_slice(name_b);
        zip.extend_from_slice(&comp_data);

        let cd_offset = zip.len() as u32;
        // Central directory header
        zip.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&method.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&(comp_data.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes()); // local offset
        zip.extend_from_slice(name_b);
        let cd_size = (zip.len() as u32) - cd_offset;

        // EOCD
        zip.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_offset.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip
    }

    #[test]
    fn extract_zip_entry_reads_stored_and_deflated() {
        let data = b"hello onnxruntime dynamic library";
        let z_stored = build_single_file_zip("ort/lib/onnxruntime.dll", data, false);
        assert_eq!(
            extract_zip_entry(&z_stored, "/lib/onnxruntime.dll")
                .unwrap()
                .as_deref(),
            Some(data.as_slice())
        );

        let z_deflate = build_single_file_zip("ort/lib/onnxruntime.dll", data, true);
        assert_eq!(
            extract_zip_entry(&z_deflate, "/lib/onnxruntime.dll")
                .unwrap()
                .as_deref(),
            Some(data.as_slice())
        );
        assert!(extract_zip_entry(&z_deflate, "/lib/missing.dll")
            .unwrap()
            .is_none());
    }

    #[test]
    fn parse_eocd_and_find_cd_entry_works() {
        let data = b"directml payload bytes";
        let zip = build_single_file_zip("bin/x64-win/DirectML.dll", data, true);
        let (cd_off, cd_size) = parse_zip_eocd(&zip).unwrap();
        let cd = &zip[cd_off as usize..(cd_off + cd_size) as usize];
        let entry = find_cd_entry(cd, "bin/x64-win/DirectML.dll")
            .unwrap()
            .unwrap();
        assert_eq!(entry.method, 8);
        assert_eq!(entry.uncomp_size, data.len());
        assert_eq!(entry.local_off, 0);
        assert!(find_cd_entry(cd, "bin/missing.dll").unwrap().is_none());
    }
}
