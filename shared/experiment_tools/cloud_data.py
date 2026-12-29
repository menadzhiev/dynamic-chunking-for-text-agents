"""One protected dataset transport shared by independent cloud experiments."""
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

SCHEMA = 'cmc.cloud_dataset.v1'
MANIFEST = 'cloud_dataset_manifest.json'
PAYLOAD = 'dataset.zip.b64'


def build(archive):
    archive = Path(archive)
    raw = archive.read_bytes()
    with zipfile.ZipFile(archive) as z:
        data = json.loads(z.read('dataset_manifest.json'))
    payload = base64.b64encode(raw)
    manifest = dict(schema=SCHEMA, dataset_id=data['dataset_id'], archive_name=archive.name,
        archive_sha256=hashlib.sha256(raw).hexdigest(), encoding='base64', payload=PAYLOAD,
        payload_sha256=hashlib.sha256(payload).hexdigest())
    target = archive.parent/'cloud'/(archive.stem+'_cloud.zip')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with zipfile.ZipFile(target) as z:
            if (set(z.namelist())=={MANIFEST,PAYLOAD} and json.loads(z.read(MANIFEST))==manifest
                    and hashlib.sha256(z.read(PAYLOAD)).hexdigest()==manifest['payload_sha256']):
                return target, manifest
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.tmp', delete=False) as file:
        temporary = Path(file.name)
    try:
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr(MANIFEST,json.dumps(manifest,ensure_ascii=False,indent=2))
            z.writestr(PAYLOAD,payload)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target, manifest
