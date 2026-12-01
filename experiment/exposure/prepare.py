"""Build immutable four-condition inputs with an approved GT review policy."""
import argparse
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps
from .common import (CONDITIONS, boxes, digest, read_csv, read_json, require, write_csv, write_json)

FIELDS = ('image_id', 'group_id', 'split', 'ab', 'control_id', 'image_path', 'label_path',
          'image_sha256', 'label_sha256', 'review_status', 'reviewer')
GATES = ('groups_reviewed', 'gt_reviewed', 'split_reviewed', 'control_reviewed', 'train_known_errors_resolved')


def review_coverage(rows, controls, gate, review_dir):
    required = {r['image_id'] for r in rows
                if r['split'] in ('val', 'test') or r['image_id'] in controls}
    mode = gate.get('gt_review_mode', 'human_full')
    require(mode in ('human_full', 'mixed'), 'Unknown GT review mode')
    if mode == 'human_full':
        for r in rows:
            if r['image_id'] in required:
                require(r['review_status'] == 'reviewed' and r['reviewer'].strip(),
                        f'GT not reviewed: {r["image_id"]}')
        return dict(mode=mode, required_rows=len(required), human_reviewed=len(required), ai_reviewed=0)

    approval = gate['gt_reviewed']
    require(isinstance(approval.get('scope_notes'), str) and approval['scope_notes'].strip(),
            'Mixed review needs the approved human-review scope and sampling rule')
    evidence = read_json(review_dir/approval['evidence'])
    ids = {r['image_id']: r for r in rows}
    targets = {}
    for field in ('required_human_ids', 'required_human_excluded_ids'):
        values = approval.get(field)
        require(isinstance(values, list) and all(isinstance(v, str) and v.strip() for v in values),
                f'Mixed review needs an explicit {field} list')
        targets[field] = set(values)
        require(len(targets[field]) == len(values), f'Repeated IDs in {field}')
    human_ids = targets['required_human_ids']
    excluded_ids = targets['required_human_excluded_ids']
    require(human_ids <= ids.keys(), 'Human-review target missing from manifest')
    require(not excluded_ids & ids.keys(), 'Required exclusion still present in manifest')
    records, exclusions = {}, {}
    for field, destination in [('records', records), ('exclusions', exclusions)]:
        items = evidence.get(field)
        require(isinstance(items, list), f'Mixed review evidence needs {field}')
        for item in items:
            require(isinstance(item, dict), f'Invalid mixed review item in {field}')
            image_id = item.get('image_id')
            require(isinstance(image_id, str) and image_id.strip() and image_id not in destination,
                    f'Blank or duplicate ID in {field}')
            require(item.get('method') in ('human', 'ai') and
                    isinstance(item.get('reviewer'), str) and item['reviewer'].strip() and
                    isinstance(item.get('basis'), str) and item['basis'].strip(),
                    f'Missing review method, reviewer or basis: {image_id}')
            destination[image_id] = item

    require(required | human_ids <= records.keys(), 'Mixed review evidence missing required images')
    require(records.keys() <= ids.keys(), 'Review record references image outside manifest')
    require(not exclusions.keys() & ids.keys(), 'Excluded image still present in manifest')
    require(excluded_ids <= exclusions.keys(), 'Missing evidence for required exclusions')
    for image_id, item in exclusions.items():
        require(item.get('decision') == 'exclude', f'Unresolved exclusion: {image_id}')
        require(image_id not in excluded_ids or item['method'] == 'human',
                f'Human exclusion review missing: {image_id}')
    for image_id, item in records.items():
        row = ids[image_id]
        require(all(item.get(k) == row[k] for k in ('image_sha256', 'label_sha256')),
                f'Review evidence hash mismatch: {image_id}')
        require(item.get('decision') == 'keep', f'GT decision still open: {image_id}')
        human = item['method'] == 'human'
        expected_status = 'reviewed' if human else 'ai_reviewed'
        require(row['review_status'] == expected_status and row['reviewer'].strip() == item['reviewer'].strip(),
                f'Manifest and GT review evidence disagree: {image_id}')
        require(image_id not in human_ids or human, f'Human GT review missing: {image_id}')
    counts = Counter(records[i]['method'] for i in required)
    return dict(mode=mode, required_rows=len(required), human_reviewed=counts['human'],
                ai_reviewed=counts['ai'], required_human_targets=len(human_ids),
                required_human_exclusions=len(excluded_ids))


def prepare(manifest, review, out):
    manifest, review, out = map(lambda p: Path(p).resolve(), (manifest, review, out))
    require(not out.exists(), 'Output exists; use a new bundle version')
    rows = read_csv(manifest)
    require(rows and set(FIELDS).issubset(rows[0]), f'CSV needs fields: {FIELDS}')
    ids = {r['image_id']: r for r in rows}
    require(len(ids) == len(rows) and all(ids), 'Duplicate/empty image_id')
    gate = read_json(review)
    require(gate.get('manifest_sha256') == digest(manifest), 'Review manifest hash mismatch')
    for key in GATES:
        item = gate.get(key, {})
        require(item.get('approved') is True and str(item.get('reviewer', '')).strip(), f'Not reviewed: {key}')
        evidence = (review.parent/str(item.get('evidence', ''))).resolve()
        require(evidence.is_file(), f'Missing review evidence: {key}')
    team_path = None
    if 'team_approval' in gate:
        team_path = (review.parent/gate['team_approval']).resolve()
        require(team_path.is_file(), 'Missing team approval record')
        team_approval = read_json(team_path)
        require(team_approval.get('manifest_sha256') == gate['manifest_sha256'],
                'Team approval belongs to a different manifest')
        require(all(gate[key].get('approval_evidence') == gate['team_approval'] for key in GATES),
                'Approval gates refer to different team records')
    group_splits, group_ab, hashes, paths = {}, {}, {}, set()
    for r in rows:
        require(r['split'] in ('train', 'val', 'test') and r['group_id'].strip(), 'Invalid split/group')
        g = r['group_id']
        require(group_splits.setdefault(g, r['split']) == r['split'], f'Group crosses split: {g}')
        if r['split'] == 'test':
            require(r['ab'] in ('A', 'B'), f'Test needs A/B: {r["image_id"]}')
            require(group_ab.setdefault(g, r['ab']) == r['ab'], f'Group crosses A/B: {g}')
        else:
            require(not r['ab'] and not r['control_id'], 'Only Test rows have ab/control_id')
        for field in ('image_path', 'label_path'):
            p = (manifest.parent/r[field]).resolve()
            require(p.is_file() and digest(p) == r[field.replace('_path', '_sha256')], f'Hash mismatch: {p}')
            r[field] = str(p)
        require(r['image_path'] not in paths, 'Same image path repeated')
        paths.add(r['image_path'])
        # Byte-identical originals must not cross the reviewed splits.
        require(hashes.setdefault(r['image_sha256'], r['split']) == r['split'], 'Exact image crosses splits')
        r['_boxes'] = boxes(r['label_path'])
        with Image.open(r['image_path']) as im:
            im.load()
            require(im.getexif().get(274, 1) == 1, 'Normalize EXIF orientation before review')
            r['_size'] = list(im.size)
    test = [r for r in rows if r['split'] == 'test']
    val = [r for r in rows if r['split'] == 'val']
    require(test and val and {r['ab'] for r in test} == {'A', 'B'}, 'Need Val and Test A/B')
    controls = [r['control_id'] for r in test]
    require(len(set(controls)) == len(test), 'A control is used more than once')
    require(all(c in ids and ids[c]['split'] == 'train' for c in controls), 'Control must be independent Train')
    coverage = review_coverage(rows, set(controls), gate, review.parent)
    require(sum(len(r['_boxes']) for r in test) and sum(len(r['_boxes']) for r in val), 'No GT for AP')
    common = [r for r in rows if r['split'] == 'train' and r['image_id'] not in controls]
    require(common, 'No common training images left')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/'bundle'
        (stage/'images').mkdir(parents=True)
        (stage/'labels').mkdir()
        for i, r in enumerate(sorted(rows, key=lambda x: x['image_id'])):
            alias = f'im_{i:05d}'
            image = 'images/'+alias+Path(r['image_path']).suffix.lower()
            label = 'labels/'+alias+'.txt'
            shutil.copyfile(r['image_path'], stage/image)
            shutil.copyfile(r['label_path'], stage/label)
            require(digest(stage/image) == r['image_sha256'] and digest(stage/label) == r['label_sha256'],
                    'Source changed during copy')
            r['image'], r['label'] = image, label
        # Both control and exposed slot images use exactly the same PNG/flip processing.
        for r in rows:
            if r['split'] == 'test' or r['image_id'] in controls:
                alias = Path(r['image']).stem+'_flip'
                r['flip_image'] = 'images/'+alias+'.png'
                with Image.open(stage/r['image']) as im:
                    ImageOps.mirror(im.convert('RGB')).save(stage/r['flip_image'])
                flipped = [[c, 1-x, y, w, h] for c,x,y,w,h in r['_boxes']]
                (stage/'labels'/f'{alias}.txt').write_text(
                    ''.join(' '.join(f'{v:.12g}' for v in b)+'\n' for b in flipped), encoding='utf-8')
                require(len(boxes(stage/'labels'/f'{alias}.txt')) == len(r['_boxes']), 'Flip count mismatch')
        lists = stage/'lists'
        lists.mkdir()
        for split, selected in [('val', val), ('test', test)]:
            (lists/f'{split}.txt').write_text(''.join('./../'+r['image']+'\n' for r in selected), encoding='utf-8')
        mappings = []
        for condition in CONDITIONS:
            train = [r['image'] for r in common]
            for r in test:
                exposed = condition == '100' or condition == '50'+r['ab']
                source = r if exposed else ids[r['control_id']]
                train.append(source['flip_image'])
                mappings.append(dict(condition=condition, test_id=r['image_id'], group_id=r['group_id'],
                                     ab=r['ab'], control_id=r['control_id'], source_id=source['image_id'],
                                     exposed=exposed, image=source['flip_image']))
            require(len(train) == len(set(train)), 'Repeated training file')
            (lists/f'train_{condition}.txt').write_text(''.join('./../'+p+'\n' for p in train), encoding='utf-8')
        write_csv(stage/'slot_mapping.csv', mappings)
        records = [{k: r[k] for k in ('image_id','group_id','split','ab','control_id','image','label','image_sha256',
                                     'label_sha256','review_status','reviewer')} | {'size':r['_size']} for r in rows]
        write_json(stage/'plan.json', dict(schema_version=1, conditions=list(CONDITIONS), records=records,
                   train_count=len(common)+len(test), gt_version=digest(manifest), review_sha256=digest(review),
                   gt_review_coverage=coverage,
                   sizes={s:sum(r['split']==s for r in rows) for s in ('train','val','test')},
                   exposure_counts={c:sum(m['condition']==c and m['exposed'] for m in mappings) for c in CONDITIONS}))
        shutil.copyfile(manifest, stage/'reviewed_manifest.csv')
        shutil.copyfile(review, stage/'review_approvals.json')
        for key in GATES:
            p=(review.parent/gate[key]['evidence']).resolve()
            dest=stage/'evidence'/f'{key}{p.suffix}'
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(p,dest)
        if team_path is not None:
            shutil.copyfile(team_path, stage/'evidence/team_approval_record.json')
        write_json(stage/'bundle.lock.json', {'files':{p.relative_to(stage).as_posix():digest(p)
                   for p in sorted(stage.rglob('*')) if p.is_file()}})
        stage.rename(out)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--review',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    print(prepare(a.manifest,a.review,a.out))


if __name__=='__main__':
    main()
