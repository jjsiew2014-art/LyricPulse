#![windows_subsystem = "windows"]

use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::process::{self, Command};

const TRAILER_MAGIC: &[u8; 8] = b"LPSETUP2";
const TRAILER_LEN: u64 = 40;

#[repr(C)]
struct Trailer {
    gui_offset: u64,
    gui_size: u64,
    app_offset: u64,
    app_size: u64,
}

fn read_u64_le(buf: &[u8]) -> u64 {
    let arr: [u8; 8] = buf.try_into().unwrap();
    u64::from_le_bytes(arr)
}

fn read_trailer(file: &mut File) -> io::Result<Trailer> {
    let file_len = file.metadata()?.len();
    if file_len < TRAILER_LEN {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Installer trailer missing"));
    }
    file.seek(SeekFrom::End(-(TRAILER_LEN as i64)))?;
    let mut buf = [0u8; 40];
    file.read_exact(&mut buf)?;
    if &buf[0..8] != TRAILER_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid installer magic"));
    }
    let gui_offset = read_u64_le(&buf[8..16]);
    let gui_size = read_u64_le(&buf[16..24]);
    let app_offset = read_u64_le(&buf[24..32]);
    let app_size = read_u64_le(&buf[32..40]);

    let end_limit = file_len - TRAILER_LEN;
    if gui_offset.saturating_add(gui_size) > end_limit || app_offset.saturating_add(app_size) > end_limit {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Corrupted installer offsets"));
    }
    Ok(Trailer {
        gui_offset,
        gui_size,
        app_offset,
        app_size,
    })
}

fn copy_slice(src: &mut File, offset: u64, mut remaining: u64, dst_path: &PathBuf) -> io::Result<()> {
    src.seek(SeekFrom::Start(offset))?;
    let mut dst = File::create(dst_path)?;
    let mut buf = vec![0u8; 256 * 1024];
    while remaining > 0 {
        let to_read = (remaining as usize).min(buf.len());
        let n = src.read(&mut buf[..to_read])?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Truncated payload"));
        }
        dst.write_all(&buf[..n])?;
        remaining -= n as u64;
    }
    dst.flush()?;
    Ok(())
}

fn run() -> i32 {
    let exe_path = match env::current_exe() {
        Ok(p) => p,
        Err(_) => return 1,
    };
    let mut exe_file = match File::open(&exe_path) {
        Ok(f) => f,
        Err(_) => return 1,
    };
    let trailer = match read_trailer(&mut exe_file) {
        Ok(t) => t,
        Err(_) => return 2,
    };

    let temp_gui = env::temp_dir().join(format!("LyricPulse_Setup_{}.exe", process::id()));
    if copy_slice(&mut exe_file, trailer.gui_offset, trailer.gui_size, &temp_gui).is_err() {
        let _ = fs::remove_file(&temp_gui);
        return 3;
    }
    drop(exe_file);

    let mut cmd = Command::new(&temp_gui);
    cmd.arg("--payload-exe")
        .arg(&exe_path)
        .arg("--payload-offset")
        .arg(trailer.app_offset.to_string())
        .arg("--payload-size")
        .arg(trailer.app_size.to_string());
    for arg in env::args_os().skip(1) {
        cmd.arg(arg);
    }

    let code = match cmd.status() {
        Ok(st) => st.code().unwrap_or(0),
        Err(_) => 4,
    };

    let _ = fs::remove_file(&temp_gui);
    code
}

fn main() {
    process::exit(run());
}
