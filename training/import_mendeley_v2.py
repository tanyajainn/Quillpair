"""QuillPair V2. Local import of Mendeley Data, DOI 10.17632/ghvhwcpkbg.1.
Run from the repository root with python -B -m training.import_mendeley_v2.
Dependencies: QuillPair preprocessing, rarfile>=4.2, 7-Zip or Windows tar for compressed RARs.
"""
import csv
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import random
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, BadZipFile
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageOps
import rarfile
from quillpair.preprocessing.threshold import threshold_image
from quillpair.preprocessing.crop import crop_signature
from quillpair.preprocessing.normalize import normalize_signature

BASE = Path.home() / "QuillPairData" / "real"
ZIP = Path.home() / "Downloads" / "Offline Handwriting Signature.zip"
RANGES = [(1,100),(101,200),(201,300),(301,400),(401,420)]
EXT = {".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp",".jfif"}
MIB = 1024**2


def check(ok, message):
    if not ok:
        raise ValueError(message)


def safe_path(name):
    p = PureWindowsPath(name)
    check(not p.drive and not p.root and p.parts and len(name)<220,
          "Unusable archive path.")
    for part in p.parts:
        check(part not in ('..','.') and not part.endswith((' ','.')) and
              not re.search(r'[<>:"|?*\x00-\x1f]',part) and
              not PureWindowsPath(part).is_reserved(), "Unsafe archive path.")
    return Path(*p.parts)


def inventory(archive, lo, hi, count=30):
    by_folder = defaultdict(list)
    files = {}
    types = Counter()
    total = 0
    with rarfile.RarFile(archive, errors="strict") as rar:
        entries = rar.infolist()
        check(len(entries)<=20000 and not rar.needs_password(), "Unsupported archive.")
        for member in entries:
            check(not member.is_symlink() and not getattr(member, 'file_redir', None),
                  "Archive links are not accepted.")
            p = safe_path(member.filename)
            if member.is_dir():
                continue
            check(member.is_file() and 0 <= member.file_size <= 32*MIB,"Unexpected file size or type.")
            total += member.file_size
            check(total <= 6*1024*MIB, "Unexpected RAR expansion size.")
            key = p.as_posix().casefold()
            check(key not in files,"Duplicate archive path.")
            files[key] = (member.filename,member.file_size,member.compress_type)
            types[p.suffix.lower()] += 1
            if p.suffix.lower() in EXT and not p.name.startswith('._') and '__MACOSX' not in p.parts:
                by_folder[p.parent].append(p)
    sizes=Counter(map(len,by_folder.values()))
    print(f"  Image folders: {len(by_folder)} | images per folder: {dict(sizes)} | types: {dict(types)}")
    print("  Folder ID patterns (letters masked):", dict(Counter(re.sub(r'[a-zA-Z]+','X',re.sub(r'\d+','#',p.name))[:30] for p in by_folder).most_common(4)))
    check(len(by_folder)==hi-lo+1,
          f"Expected {hi-lo+1} signer folders. Stopped before guessing labels.")
    groups={}
    for folder, paths in by_folder.items():
        nums = re.findall(r'[0-9]+',folder.name)
        check(len(nums)==1, "Signer folder names are ambiguous. Check the local archive layout.")
        fid=int(nums[0])
        check(lo<=fid<=hi and fid not in groups, f"Folder ID outside {lo}-{hi} or repeated.")
        groups[fid]=sorted(paths, key=lambda x:x.as_posix())
    for fid, paths in sorted(groups.items()):
        if len(paths)!=count:
            print(f"  Holding M{fid:04d} for review ({len(paths)} images)", flush=True)
    return files,groups,total


def unpack(archive, dest, files):
    dest.mkdir()
    if all(rec[2]==rarfile.RAR_M0 for rec in files.values()):
        with rarfile.RarFile(archive) as rar:
            for name,_,_ in files.values():
                out=dest/safe_path(name)
                out.parent.mkdir(parents=True,exist_ok=True)
                with rar.open(name) as src, out.open('xb') as dst:
                    shutil.copyfileobj(src,dst)
    else:
        choices = [Path(os.environ.get(v,'C:/Program Files'))/'7-Zip'/'7z.exe'
                   for v in ('ProgramFiles','ProgramW6432','ProgramFiles(x86)')]
        exe=next((str(p) for p in choices if p.is_file()),None) or shutil.which('7z') or shutil.which('7zz')
        tar=shutil.which('tar') if sys.platform=='win32' else shutil.which('bsdtar')
        if exe:
            cmd=[exe,'x','-y','-aos','-o'+str(dest),str(archive)]
        elif tar:
            cmd=[tar,'-xf',str(archive),'-C',str(dest)]
        else:
            raise ValueError("Compressed RAR needs 7-Zip. Install 7-Zip and run again.")
        status=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE,timeout=1800)
        check(status.returncode==0, "RAR extraction failed. Install current 7-Zip and retry. If installed, check archive integrity.")
    for name,expected,_ in files.values():
        p=dest/safe_path(name)
        check(p.resolve().is_relative_to(dest.resolve()) and p.is_file() and p.stat().st_size==expected,
              "An extracted file failed validation.")


def read_gray(path):
    with Image.open(path,formats=["PNG","JPEG","BMP","TIFF","WEBP"]) as im:
        check(31<=min(im.size) and im.width*im.height<=24000000 and getattr(im,'n_frames',1)==1,
              "Unsupported dimensions or multiple frames.")
        rgba=ImageOps.exif_transpose(im).convert("RGBA")
        paper=Image.new("RGB",rgba.size,"white")
        paper.paste(rgba,mask=rgba.getchannel("A"))
        gray=np.asarray(paper.convert("L"))
    check(np.ptp(gray)>=10,"Very low contrast")
    return gray


def process(path):
    gray=read_gray(path)
    mask=threshold_image(gray,method="adaptive")
    check(0<np.count_nonzero(mask)<mask.size*.65,"Empty or excessive foreground")
    result=normalize_signature(crop_signature(mask))
    check(result.shape==(128,256) and np.any(result),"Empty output")
    return result


def table(path,header,rows):
    with path.open('w',encoding='utf-8',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(header)
        w.writerows(rows)


def pairs(groups,seed):
    # One positive and one negative per anchor. Cycle through different
    # writers before repeating a writer. A fresh seed changes the pairing.
    rng=random.Random(seed)
    rows=[]
    for key, samples in sorted(groups.items()):
        samples=samples.copy()
        rng.shuffle(samples)
        others=sorted(set(groups)-{key})
        rng.shuffle(others)
        for i,a in enumerate(samples):
            rows.append((a,samples[(i+1)%len(samples)],1))
            rows.append((a,rng.choice(groups[others[i%len(others)]]),0))
    return rows


def run(source, root, ranges=RANGES, count=30, split_sizes=(336,42,42)):
    target=root/'mendeley-v1'
    check(source.is_file(),f"Missing {source.name} in Downloads.")
    check(not target.exists(),"Dataset already exists. Existing files left unchanged.")
    root.mkdir(parents=True,exist_ok=True)
    ids=[i for lo,hi in ranges for i in range(lo,hi+1)]
    check(len(ids)==sum(split_sizes)==len(set(ids)) and min(split_sizes)>=2,"Invalid split.")
    random.Random(2027).shuffle(ids)
    labels={}
    start=0
    for key,n in zip(('train','validation','test'),split_sizes):
        labels.update(dict.fromkeys(ids[start:start+n],key))
        start+=n
    buckets={key:defaultdict(list) for key in labels.values()}
    seen=defaultdict(list)
    counts={}
    held={}
    archive_for={}
    issues=[]
    with TemporaryDirectory(prefix='qp_import_',dir=root) as tmp, ZipFile(source) as z:
        out=Path(tmp)/'ready'
        items=[f for f in z.infolist() if not f.is_dir()]
        members={PureWindowsPath(f.filename).name.lower():f for f in items}
        expected={f'{lo}-{hi}.rar' for lo,hi in ranges}
        check(set(members)==expected and len(items)==len(expected),"Unexpected outer ZIP layout.")
        for lo,hi in ranges:
            name=f'{lo}-{hi}.rar'
            print('Checking',name,flush=True)
            item=members[name]
            check(0<item.file_size<=2*1024*MIB,"Unexpected RAR size.")
            with TemporaryDirectory(dir=tmp) as stage:
                rar=Path(stage)/name
                with z.open(item) as src,rar.open('xb') as dst:
                    shutil.copyfileobj(src,dst,1024*1024)
                files,groups,needed=inventory(rar,lo,hi,count)
                check(shutil.disk_usage(root).free>needed+1024*MIB,"Insufficient free space.")
                extracted=Path(stage)/'files'
                unpack(rar,extracted,files)
                for fid,paths in sorted(groups.items()):
                    signer=f"M{fid:04d}"
                    split=labels[fid]
                    counts[signer]=len(paths)
                    archive_for[signer]=name
                    if len(paths)!=count:
                        held[signer]="unexpected-count"
                    dest=out/split/signer
                    dest.mkdir(parents=True)
                    for j,p in enumerate(paths):
                        try:
                            image=process(extracted/p)
                        except (OSError, ValueError, Image.DecompressionBombError) as exc:
                            issues.append((signer,j,'invalid',type(exc).__name__))
                            continue
                        digest=hashlib.sha256(image.tobytes()).digest()
                        path=dest/f"{j:02d}.png"
                        if not seen[digest]:
                            Image.fromarray(image).save(path)
                        seen[digest].append((signer,j,path))
                    if fid%25==0 or fid==hi:
                        print(f"  Processed through signer {fid} | {len(seen)} unique images",flush=True)
        # Resolve duplicate groups only after every archive has been inspected.
        candidates=defaultdict(list)
        for records in seen.values():
            first,idx,path=records[0]
            if any(s!=first for s,_,_ in records):
                path.unlink()
                for signer,j,_ in records:
                    issues.append((signer,j,'cross-signer',f"group {first}/{idx}"))
                continue
            candidates[first].append((idx,path))
            for signer,j,_ in records[1:]:
                issues.append((signer,j,'duplicate',f"same mask as index {idx}"))
        for signer in sorted(counts):
            if len(candidates[signer])<3:
                held.setdefault(signer,"too-few-usable")
            for j,path in candidates[signer]:
                if signer in held:
                    path.unlink()
                    issues.append((signer,j,held[signer],"folder held for review"))
                else:
                    buckets[path.parent.parent.name][signer].append(path.relative_to(out).as_posix())
            if signer in held:
                (out/labels[int(signer[1:])]/signer).rmdir()
        reasons=Counter(row[2] for row in issues)
        print("Excluded images by reason:",dict(reasons))
        print("Held folders:",len(held))
        audit=[]
        for lo,hi in ranges:
            name=f"{lo}-{hi}.rar"
            totals=Counter(row[2] for row in issues if archive_for[row[0]]==name)
            raw=sum(n for s,n in counts.items() if archive_for[s]==name)
            audit.append([name,raw,raw-sum(totals.values()),*(totals[r] for r in sorted(reasons))])
            print(name, "raw",raw,"kept",raw-sum(totals.values()),dict(totals))
        from tempfile import mkdtemp
        review=Path(mkdtemp(prefix="import-review-",dir=root))
        print("Audit folder:",review,flush=True)
        table(review/'archives.csv',['archive','raw','kept',*sorted(reasons)],audit)
        table(review/'issues.csv',['signer','index','reason','detail'],sorted(issues))
        table(review/'held.csv',['signer','raw','usable_before_hold','reason'],
              [(s,counts[s],len(candidates[s]),held[s]) for s in sorted(held)])
        report=dict(doi="10.17632/ghvhwcpkbg.1",seed=2027,issues=len(issues),splits={},
                    raw=sum(counts.values()),unique_masks=len(seen),held=held,
                    exclusions=dict(reasons),audit=review.name)
        for index,key in enumerate(('train','validation','test')):
            groups=buckets[key]
            check(len(groups)>=2, f"Insufficient writers in {key}. See audit folder.")
            rows=[(path,signer) for signer,v in sorted(groups.items()) for path in v]
            links=pairs(groups,2027+index)
            table(out/key/'images.csv',['path','family'],rows)
            table(out/key/'pairs.csv',['left','right','label'],links)
            report['splits'][key]=dict(writers=len(groups),images=len(rows),pairs=len(links))
            print(key,report['splits'][key])
        check(sum(v['images'] for v in report['splits'].values())+len(issues)==report['raw'],
              "Image accounting mismatch.")
        (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        (out/'SOURCE.txt').write_text(
            "Jafar Majidpour, Fatih Ozyurt, Mohammed Hussein Abdalla and Tarik A. Rashid (2023). "
            "Offline Handwriting Signature, Mendeley Data V1. https://doi.org/10.17632/ghvhwcpkbg.1\n"
            "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/\n"
            "Changes: grayscale, adaptive threshold, crop, resize, relabel, remove exact duplicate masks, split and pair.\n",
            encoding='utf8')
        out.rename(target)
        print('IMPORT COMPLETE:',target)


if __name__=='__main__':
    try:
        run(ZIP,BASE)
    except (OSError,ValueError,BadZipFile,rarfile.Error,subprocess.SubprocessError) as exc:
        sys.exit(f'IMPORT STOPPED: {exc}')
