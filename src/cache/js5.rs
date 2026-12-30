use anyhow::{anyhow, bail, Context, Result};
use bzip2_rs::DecoderReader as BzDecoder;
use flate2::read::GzDecoder;
use std::collections::HashMap;
use std::io::Read;

/// Big-endian binary reader matching RuneLite's `net.runelite.cache.io.InputStream`.
pub struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    pub fn set_pos(&mut self, pos: usize) -> Result<()> {
        if pos > self.data.len() {
            bail!("BinReader::set_pos({}) out of bounds (len={})", pos, self.data.len());
        }
        self.pos = pos;
        Ok(())
    }

    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.set_pos(self.pos.checked_add(n).ok_or_else(|| anyhow!("offset overflow"))?)
    }

    pub fn peek_u8(&self) -> Result<u8> {
        self.data
            .get(self.pos)
            .copied()
            .ok_or_else(|| anyhow!("unexpected EOF at {}", self.pos))
    }

    pub fn read_u8(&mut self) -> Result<u8> {
        let b = self.peek_u8()?;
        self.pos += 1;
        Ok(b)
    }

    pub fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    pub fn read_u16(&mut self) -> Result<u16> {
        if self.pos + 2 > self.data.len() {
            bail!("unexpected EOF reading u16 at {}", self.pos);
        }
        let v = u16::from_be_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }

    pub fn read_i16(&mut self) -> Result<i16> {
        Ok(self.read_u16()? as i16)
    }

    pub fn read_u24(&mut self) -> Result<u32> {
        let a = self.read_u8()? as u32;
        let b = self.read_u8()? as u32;
        let c = self.read_u8()? as u32;
        Ok((a << 16) | (b << 8) | c)
    }

    pub fn read_u32(&mut self) -> Result<u32> {
        if self.pos + 4 > self.data.len() {
            bail!("unexpected EOF reading u32 at {}", self.pos);
        }
        let v = u32::from_be_bytes([
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ]);
        self.pos += 4;
        Ok(v)
    }

    pub fn read_i32(&mut self) -> Result<i32> {
        Ok(self.read_u32()? as i32)
    }

    pub fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    pub fn read_i64(&mut self) -> Result<i64> {
        if self.pos + 8 > self.data.len() {
            bail!("unexpected EOF reading i64 at {}", self.pos);
        }
        let v = i64::from_be_bytes(self.data[self.pos..self.pos + 8].try_into()?);
        self.pos += 8;
        Ok(v)
    }

    pub fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            bail!("unexpected EOF reading {} bytes at {} (len={})", n, self.pos, self.data.len());
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    /// RuneLite `readBigSmart`: high bit 0 -> u16, high bit 1 -> i32 & 0x7FFFFFFF.
    pub fn read_big_smart(&mut self) -> Result<u32> {
        if (self.peek_u8()? as i8) >= 0 {
            Ok(self.read_u16()? as u32)
        } else {
            Ok(self.read_u32()? & 0x7FFF_FFFF)
        }
    }

    /// RuneLite `readBigSmart2`: high bit 1 -> i32 & 0x7FFFFFFF, else u16 (32767 => -1).
    pub fn read_big_smart2(&mut self) -> Result<i32> {
        if (self.peek_u8()? as i8) < 0 {
            Ok((self.read_u32()? & 0x7FFF_FFFF) as i32)
        } else {
            let v = self.read_u16()? as i32;
            Ok(if v == 32767 { -1 } else { v })
        }
    }

    /// RuneLite `readShortSmart`: <128 -> u8 - 64, else u16 - 0xC000.
    pub fn read_short_smart(&mut self) -> Result<i32> {
        let p = self.peek_u8()?;
        if p < 128 {
            Ok(self.read_u8()? as i32 - 64)
        } else {
            Ok(self.read_u16()? as i32 - 0xC000)
        }
    }

    /// RuneLite `readUnsignedShortSmart`: <128 -> u8, else u16 - 0x8000.
    pub fn read_u16_smart(&mut self) -> Result<u32> {
        let p = self.peek_u8()?;
        if p < 128 {
            Ok(self.read_u8()? as u32)
        } else {
            Ok((self.read_u16()? as u32).saturating_sub(0x8000))
        }
    }

    /// RuneLite `readUnsignedShortSmartMinusOne`.
    pub fn read_u16_smart_minus_one(&mut self) -> Result<i32> {
        let p = self.peek_u8()?;
        if p < 128 {
            Ok(self.read_u8()? as i32 - 1)
        } else {
            Ok(self.read_u16()? as i32 - 0x8001)
        }
    }

    /// RuneLite `readString2` (0-prefixed null-terminated Jagex string).
    pub fn read_string2(&mut self) -> Result<String> {
        let prefix = self.read_u8()?;
        if prefix != 0 {
            bail!("invalid jstr2 prefix {}", prefix);
        }
        self.read_string()
    }

    /// Null-terminated CP1252/ASCII Jagex string.
    pub fn read_string(&mut self) -> Result<String> {
        let start = self.pos;
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            if b == 0 {
                return Ok(String::from_utf8_lossy(&self.data[start..self.pos - 1]).into_owned());
            }
        }
        bail!("unterminated string starting at {}", start);
    }

    /// Skip RuneLite `readParams` (opcode 249).
    pub fn skip_params(&mut self) -> Result<()> {
        let count = self.read_u8()? as usize;
        for _ in 0..count {
            let typ = self.read_u8()?;
            let _param_id = self.read_u24()?;
            match typ {
                1 => {
                    let _ = self.read_string()?;
                }
                2 => {
                    let _ = self.read_i64()?;
                }
                _ => {
                    let _ = self.read_i32()?;
                }
            }
        }
        Ok(())
    }
}

/// Decompress a JS5 container (OpenRS2 `.dat` group payload).
/// Header: `[compression: u8][compressed_len: u32]([uncompressed_len: u32] if compressed)[payload][optional 2-byte version]`
pub fn decompress_js5_container(raw: &[u8]) -> Result<Vec<u8>> {
    if raw.len() < 5 {
        bail!("JS5 container too short: {} bytes", raw.len());
    }
    let compression = raw[0];
    let comp_len = u32::from_be_bytes([raw[1], raw[2], raw[3], raw[4]]) as usize;
    match compression {
        0 => {
            let end = 5 + comp_len;
            if end > raw.len() {
                bail!("JS5 uncompressed length {} exceeds container {}", comp_len, raw.len());
            }
            Ok(raw[5..end].to_vec())
        }
        1 => {
            if raw.len() < 9 + comp_len {
                bail!("JS5 bzip2 payload truncated: need {}, have {}", 9 + comp_len, raw.len());
            }
            let uncomp_len = u32::from_be_bytes([raw[5], raw[6], raw[7], raw[8]]) as usize;
            let payload = &raw[9..9 + comp_len];
            // OSRS strips the 4-byte "BZh1" header from bzip2 payloads.
            let mut prefixed = Vec::with_capacity(4 + payload.len());
            prefixed.extend_from_slice(b"BZh1");
            prefixed.extend_from_slice(payload);
            let mut dec = BzDecoder::new(&prefixed[..]);
            let mut out = Vec::with_capacity(uncomp_len);
            dec.read_to_end(&mut out).context("bzip2 decompression failed")?;
            Ok(out)
        }
        2 => {
            if raw.len() < 9 + comp_len {
                bail!("JS5 gzip payload truncated: need {}, have {}", 9 + comp_len, raw.len());
            }
            let uncomp_len = u32::from_be_bytes([raw[5], raw[6], raw[7], raw[8]]) as usize;
            let payload = &raw[9..9 + comp_len];
            let mut dec = GzDecoder::new(payload);
            let mut out = Vec::with_capacity(uncomp_len);
            dec.read_to_end(&mut out).context("gzip decompression failed")?;
            Ok(out)
        }
        other => bail!("unsupported JS5 compression type {}", other),
    }
}

/// Parsed JS5 Index 255 reference table for a single cache index.
#[derive(Debug, Clone)]
pub struct ReferenceTable {
    pub protocol: u8,
    pub revision: i32,
    pub groups: HashMap<u32, GroupMeta>,
}

#[derive(Debug, Clone)]
pub struct GroupMeta {
    pub id: u32,
    pub revision: i32,
    pub file_ids: Vec<u32>,
}

impl ReferenceTable {
    pub fn parse(decompressed: &[u8]) -> Result<Self> {
        let mut r = BinReader::new(decompressed);
        let protocol = r.read_u8()?;
        if !(5..=7).contains(&protocol) {
            bail!("unsupported JS5 reference table protocol {}", protocol);
        }
        let revision = if protocol >= 6 { r.read_i32()? } else { 0 };
        let flags = r.read_u8()?;
        let named = (flags & 1) != 0;
        let sized = (flags & 4) != 0;

        let read_count = |r: &mut BinReader| -> Result<u32> {
            if protocol >= 7 {
                r.read_big_smart()
            } else {
                Ok(r.read_u16()? as u32)
            }
        };

        let group_count = read_count(&mut r)? as usize;
        let mut group_ids = Vec::with_capacity(group_count);
        let mut last = 0u32;
        for _ in 0..group_count {
            last = last.wrapping_add(read_count(&mut r)?);
            group_ids.push(last);
        }

        if named {
            r.skip(group_count * 4)?;
        }
        // CRCs
        r.skip(group_count * 4)?;
        if sized {
            r.skip(group_count * 8)?;
        }

        let mut revisions = Vec::with_capacity(group_count);
        for _ in 0..group_count {
            revisions.push(r.read_i32()?);
        }

        let mut file_counts = Vec::with_capacity(group_count);
        for _ in 0..group_count {
            file_counts.push(read_count(&mut r)? as usize);
        }

        let mut groups = HashMap::with_capacity(group_count);
        for i in 0..group_count {
            let n = file_counts[i];
            let mut fids = Vec::with_capacity(n);
            let mut last_f = 0u32;
            for _ in 0..n {
                last_f = last_f.wrapping_add(read_count(&mut r)?);
                fids.push(last_f);
            }
            groups.insert(
                group_ids[i],
                GroupMeta {
                    id: group_ids[i],
                    revision: revisions[i],
                    file_ids: fids,
                },
            );
        }

        Ok(Self {
            protocol,
            revision,
            groups,
        })
    }
}

/// Unpack a multi-file JS5 archive group into `file_id -> bytes`, matching `ArchiveFiles.loadContents`.
pub fn unpack_group_files(decompressed: &[u8], file_ids: &[u32]) -> Result<HashMap<u32, Vec<u8>>> {
    let mut out = HashMap::with_capacity(file_ids.len());
    if file_ids.is_empty() {
        return Ok(out);
    }
    if file_ids.len() == 1 {
        out.insert(file_ids[0], decompressed.to_vec());
        return Ok(out);
    }

    let files_count = file_ids.len();
    if decompressed.is_empty() {
        bail!("empty multi-file archive");
    }
    let chunks = *decompressed.last().unwrap() as usize;
    let footer_bytes = 1 + chunks * files_count * 4;
    if footer_bytes > decompressed.len() {
        bail!(
            "multi-file archive footer {} exceeds payload {}",
            footer_bytes,
            decompressed.len()
        );
    }

    let mut r = BinReader::new(decompressed);
    r.set_pos(decompressed.len() - footer_bytes)?;

    let mut chunk_sizes = vec![vec![0usize; chunks]; files_count];
    let mut total_sizes = vec![0usize; files_count];

    for c in 0..chunks {
        let mut acc: i32 = 0;
        for f in 0..files_count {
            let delta = r.read_i32()?;
            acc = acc.wrapping_add(delta);
            if acc < 0 {
                bail!("negative chunk size {} in archive", acc);
            }
            let sz = acc as usize;
            chunk_sizes[f][c] = sz;
            total_sizes[f] += sz;
        }
    }

    let mut buffers: Vec<Vec<u8>> = total_sizes.into_iter().map(Vec::with_capacity).collect();
    r.set_pos(0)?;
    for c in 0..chunks {
        for f in 0..files_count {
            let sz = chunk_sizes[f][c];
            let slice = r.read_bytes(sz)?;
            buffers[f].extend_from_slice(slice);
        }
    }

    for (fid, buf) in file_ids.iter().copied().zip(buffers.into_iter()) {
        out.insert(fid, buf);
    }
    Ok(out)
}
