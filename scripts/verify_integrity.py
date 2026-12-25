#!/usr/bin/env python3
"""对冻结交付包做独立内容哈希核验（不属于统计实验）。"""
from __future__ import annotations
from pathlib import Path
import csv,hashlib,sys
ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'provenance/FILE_MANIFEST.csv'

def _matches(data: bytes, expected_size: int, expected_sha: str) -> bool:
    """原始字节一致，或仅因 Windows 检出把 LF 转成 CRLF 导致的差异。"""
    if len(data) == expected_size and hashlib.sha256(data).hexdigest() == expected_sha:
        return True
    lf = data.replace(b'\r\n', b'\n')
    return lf != data and len(lf) == expected_size and hashlib.sha256(lf).hexdigest() == expected_sha


def main():
    if not MANIFEST.exists(): raise SystemExit('缺少文件清单 provenance/FILE_MANIFEST.csv')
    failed=[];checked=0
    for row in csv.DictReader(MANIFEST.open(encoding='utf-8',newline='')):
        p=ROOT/row['path']
        if not p.is_file():failed.append((row['path'],'文件缺失'));continue
        if not _matches(p.read_bytes(), int(row['bytes']), row['sha256']):
            failed.append((row['path'],'字节大小或哈希不符'))
        checked+=1
    print(f'交付文件完整性检查：已校验 {checked} 个文件，错误 {len(failed)} 个')
    for a,b in failed[:30]:print('  ERROR:',a,b)
    if failed:sys.exit(1)
if __name__=='__main__':main()
