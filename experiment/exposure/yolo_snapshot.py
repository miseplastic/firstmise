"""Build a verified YOLO source snapshot on a node with Git."""
import argparse
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile

from .common import YOLO_COMMIT, YOLO_SNAPSHOT, check_yolo, digest, require, write_json


def create_snapshot(repo, out):
    repo, out = Path(repo).resolve(), Path(out).resolve()
    require(not out.exists(), 'YOLO snapshot output already exists')
    require(not out.is_relative_to(repo), 'Store the snapshot outside the original YOLO checkout')
    weights = repo/'yolov5s.pt'
    require(not (repo/YOLO_SNAPSHOT).exists(), 'Snapshot source must be the original Git checkout')
    check_yolo(repo, weights)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        temp = Path(temp)
        archive = temp/'source.tar'
        subprocess.run(['git', '-C', str(repo), 'archive', '--format=tar',
                        f'--output={archive}', YOLO_COMMIT], check=True)
        stage = temp/'snapshot'
        stage.mkdir()
        skipped_doc_links = []
        with tarfile.open(archive) as tar:
            for member in tar:
                path = PurePosixPath(member.name)
                require(not path.is_absolute() and '..' not in path.parts and '\\' not in member.name,
                        f'Unexpected archive path: {member.name}')
                if member.isdir():
                    continue
                # Some upstream agent guides are aliases in the Git tree. They
                # are not used at runtime. Never follow archive symlinks.
                if member.issym() and path.suffix.lower() == '.md':
                    skipped_doc_links.append(path.as_posix())
                    continue
                require(member.isfile(), f'Unexpected archive entry: {member.name}')
                target = stage/member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, target.open('xb') as result:
                    shutil.copyfileobj(source, result)
        shutil.copyfile(weights, stage/'yolov5s.pt')
        files = {p.relative_to(stage).as_posix(): digest(p) for p in sorted(stage.rglob('*')) if p.is_file()}
        write_json(stage/YOLO_SNAPSHOT, dict(schema_version=1, commit=YOLO_COMMIT, files=files,
                                             skipped_doc_links=sorted(skipped_doc_links)))
        check_yolo(stage, stage/'yolov5s.pt')
        stage.rename(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--yolov5', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    print(create_snapshot(args.yolov5, args.out))


if __name__ == '__main__':
    main()
