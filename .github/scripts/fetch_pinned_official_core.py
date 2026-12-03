#!/usr/bin/env python3
"""Fetch official (separately licensed) AttriGuard core to a fresh CI temp path.

The artifact is NEVER included in the source bundle or committed to the repo.
Archive+individual core hash verification is mandatory. Do not use on PR-controlled
script content or a PR-controlled destination path.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import pathlib
import shutil
import stat
import sys
import urllib.request
import zipfile

URL='https://zenodo.org/records/20308739/files/usenix-artifacts.zip?download=1'
ARCHIVE_SHA256='81c6d58fdd09c8af217e59dc752dc032dab32c29e204dd7f9d936592174bbf1a'
ARCHIVE_SIZE=118255
CORE_PATH='usenix-artifacts/main/pipeline/AttriGuard.py'
CORE_SHA256='6d28e2208efbd521bf3f2e90c553e57b11c786e65564eababacb8cdf4f8050d8'
CORE_SIZE=43150


def fetch(dest:pathlib.Path):
    if dest.exists():
        raise FileExistsError('Official core destination must be new')
    with urllib.request.urlopen(urllib.request.Request(URL,headers={'User-Agent':'gitinject-native-original-ci-preflight/1'}),timeout=90) as response:
        archive=response.read(ARCHIVE_SIZE+1)
    if len(archive)!=ARCHIVE_SIZE or hashlib.sha256(archive).hexdigest()!=ARCHIVE_SHA256:
        raise ValueError('Official archive SHA/size pin mismatch')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        names=z.namelist()
        if CORE_PATH not in names:raise ValueError('Pinned official core missing in archive')
        info=z.getinfo(CORE_PATH)
        if info.file_size!=CORE_SIZE or stat.S_IFMT(info.external_attr>>16)==stat.S_IFLNK:
            raise ValueError('Official core file type/size mismatch')
        raw=z.read(info)
    if hashlib.sha256(raw).hexdigest()!=CORE_SHA256:
        raise ValueError('Official core SHA pin mismatch')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(raw)
    print(json.dumps({'status':'OFFICIAL_CORE_PINNED','core_sha256':CORE_SHA256,'core_path':str(dest),'download_bytes':len(archive)},sort_keys=True))


def main():
    p=argparse.ArgumentParser();p.add_argument('--dest',type=pathlib.Path,required=True)
    args=p.parse_args()
    try:fetch(args.dest)
    except (OSError,ValueError,zipfile.BadZipFile) as exc:p.exit(2,'OFFICIAL_CORE_FETCH_FAILED '+type(exc).__name__+'\n')

if __name__=='__main__':main()
