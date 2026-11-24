"""Bounded rclone transfers; Drive is authoritative, local files are a cache.

Never use sync/delete on the experiment. Authentication lives outside this tree.
"""
from contextlib import contextmanager
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
import uuid

from scripts.visibility_localization.core import file_hash
from ..artifacts import load_verified
from ..campaign import verify_assets


class DriveTransfer:
    def __init__(self, remote, cache, config, *, progress=print):
        self.remote = remote.rstrip('/')
        if ':' not in remote or remote.startswith('-'):
            raise ValueError('Expected rclone remote such as research:')
        self.cache = Path(cache).resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.config = str(config)
        self.progress = progress
        self.confirmed = {}

    def command(self, *args):
        # Do not expose raw rclone stderr, which may contain authentication URLs.
        result = subprocess.run(['rclone', *map(str, args), '--config', self.config,
            '--retries', '4', '--low-level-retries', '4', '--contimeout', '20s',
            '--timeout', '120s', '--log-level', 'ERROR'], capture_output=True)
        if result.returncode:
            raise RuntimeError('Drive transfer failed; check access/network. Local results retained. '
                               f'rclone exit={result.returncode}')
        return result.stdout

    def local(self, relative):
        part = PurePosixPath(str(relative))
        if part.is_absolute() or '..' in part.parts or '\\' in str(relative):
            raise ValueError('Unsafe Drive-relative path')
        path = (self.cache/str(part)).resolve()
        if not path.is_relative_to(self.cache):
            raise ValueError('Path outside local cache')
        return path

    def remote_path(self, relative):
        self.local(relative)
        return self.remote+('' if self.remote.endswith(':') else '/')+str(relative)

    def fetch(self, relative, expected=None):
        target = self.local(relative)
        if target.exists() and expected is not None and file_hash(target) == expected:
            return target
        if self.progress:
            self.progress('Drive -> Kaggle: '+str(relative), flush=True)
        # Check size before rclone writes a partial download.
        stat = json.loads(self.command('lsjson', self.remote_path(relative), '--stat'))
        if shutil.disk_usage(self.cache).free < int(stat['Size'])+512*1024**2:
            raise RuntimeError('Insufficient local disk for '+str(relative))
        target.parent.mkdir(parents=True, exist_ok=True)
        self.command('copyto', self.remote_path(relative), target, '--checksum')
        if expected is not None and file_hash(target) != expected:
            raise ValueError('Drive source checksum mismatch: '+str(relative))
        return target

    def fetch_tree(self, relative):
        target = self.local(relative)
        target.mkdir(parents=True, exist_ok=True)
        self.command('copy', self.remote_path(relative), target, '--checksum',
                     '--exclude', '*.part', '--exclude', 'inverse_diagnostics/**')
        return target

    def listing(self, relative):
        return json.loads(self.command('lsjson', self.remote_path(relative)))

    def publish(self, path):
        path = Path(path).resolve()
        relative = path.relative_to(self.cache).as_posix()
        sha = file_hash(path)
        if self.confirmed.get(relative) == sha:
            return
        remote = self.remote_path(relative)
        parent, name = relative.rsplit('/', 1)
        self.command('mkdir', self.remote_path(parent))
        existing = [x for x in self.listing(parent) if x['Name'] == name]
        if len(existing) > 1:
            raise RuntimeError('Duplicate Drive filenames: '+relative)
        if existing:
            with tempfile.TemporaryDirectory() as folder:
                other = Path(folder)/'verify'
                self.command('copyto', remote, other)
                if file_hash(other) != sha:
                    raise ValueError('Refusing to overwrite different Drive artifact: '+relative)
        else:
            self.command('copyto', path, remote, '--immutable')
            with tempfile.TemporaryDirectory() as folder:
                other = Path(folder)/'verify'
                self.command('copyto', remote, other)
                if file_hash(other) != sha:
                    raise ValueError('Drive read-back checksum mismatch: '+relative)
        self.confirmed[relative] = sha

    def commit(self, output, path, row=None):
        output = Path(output)
        # Sessions include memory adapter evidence and initialization metadata.
        for session in sorted((output/'sessions').glob('*.json')):
            self.publish(session)
        if row is not None:
            verify_assets(row, output)
            for asset in (row.get('map_context'), (row.get('embedding') or {}).get('path')):
                if asset:
                    self.publish(output/asset)
        self.publish(path)  # Record/complete dataset is the last commit marker.

    def flush_pending(self, output):
        branch = Path(output)/'kaggle_completion'
        if (branch/'campaign.json').exists():
            from ..artifacts import digest
            campaign = load_verified(branch/'campaign.json')
            if campaign['parent_campaign_sha256'] != file_hash(Path(output)/'campaign.json'):
                raise ValueError('Pending Kaggle campaign has another parent')
            self.publish(branch/'campaign.json')
        for path in sorted((branch/'records').glob('*.json')):
            if not (branch/'campaign.json').exists():
                raise ValueError('Pending record has no Kaggle campaign')
            row = load_verified(path)
            if row['campaign_id'] != digest(campaign):
                raise ValueError('Pending record belongs to another Kaggle campaign')
            self.commit(output, path, row)
        dataset = Path(output)/'dataset-kaggle-completed.json'
        if dataset.exists():
            from ..dataset import load_dataset
            complete = load_dataset(dataset)
            for row in complete['rows']:
                verify_assets(row, output)
            self.publish(dataset)

    @contextmanager
    def writer(self, output_relative):
        """Cooperative lock: legacy Colab does not honor it; stop Colab first.

        Drive filenames are not atomic locks. Re-read catches competing cooperative
        writers; this does not promise exclusion against legacy/external writers.
        Stale locks require explicit manual removal after checking no writer runs.
        """
        name = '_kaggle_writer.json'
        if any(x['Name'] == name for x in self.listing(output_relative)):
            raise RuntimeError('Drive writer marker exists. Stop other writers; inspect/remove stale marker manually.')
        token = uuid.uuid4().hex
        relative = output_relative+'/'+name
        local = self.local(relative)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(json.dumps({'session': token}), encoding='utf-8')
        self.command('copyto', local, self.remote_path(relative), '--immutable')
        check = json.loads(self.command('cat', self.remote_path(relative)))
        if check.get('session') != token or sum(x['Name'] == name for x in self.listing(output_relative)) != 1:
            raise RuntimeError('Concurrent Drive writer detected; inspect writer marker')
        try:
            yield
        finally:
            check = json.loads(self.command('cat', self.remote_path(relative)))
            if check.get('session') == token:
                self.command('deletefile', self.remote_path(relative))
                local.unlink(missing_ok=True)


class SourceCache:
    def __init__(self, transfer, selection):
        self.transfer, self.selection = transfer, selection
        self.ready = set()

    @staticmethod
    def relative(path):
        prefix = '/content/drive/MyDrive/'
        if not str(path).startswith(prefix):
            raise ValueError('Expected frozen Colab MyDrive source path: '+str(path))
        return str(path)[len(prefix):]

    def local(self, path):
        return self.transfer.local(self.relative(path))

    def prepare(self, item):
        import numpy as np
        if item['path'] not in self.ready:
            source = self.relative(item['path'])
            self.transfer.fetch(source, item['source_identity'][PurePosixPath(source).name])
            with np.load(self.local(item['path']), allow_pickle=False) as data:
                external = str(data['image_relpath'].item()) if 'image_relpath' in data else ''
            if external:
                root = PurePosixPath(source).parent
                if PurePosixPath(external).is_absolute() or '..' in PurePosixPath(external).parts:
                    raise ValueError('Unsafe external image path')
                self.transfer.fetch(str(root/external), item['source_identity'][PurePosixPath(external).name])
            self.ready.add(item['path'])
        if item['reference_json'] not in self.ready:
            source = self.relative(item['reference_json'])
            expected = self.selection['references'][item['scene_id']]
            path = self.transfer.fetch(source, expected[PurePosixPath(source).name])
            meta = json.loads(path.read_text(encoding='utf-8-sig'))['modes']['aerial']
            for key in ('map_path', 'dsm_path'):
                asset = PurePosixPath(meta[key])
                if asset.is_absolute() or '..' in asset.parts:
                    raise ValueError('Unsafe reference asset path')
                self.transfer.fetch(str(PurePosixPath(source).parent/asset), expected[asset.name])
            self.ready.add(item['reference_json'])

    def sample(self, path, *args):
        from scripts.visibility_localization.data import read_sample
        return read_sample(self.local(path), *args)

    def reference(self, path, mode):
        from scripts.visibility_localization.data import load_reference
        return load_reference(self.local(path), mode)
