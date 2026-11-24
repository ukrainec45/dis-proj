"""Keep the upstream rotation calculation, placing large destinations on disk.

This is an opt-in execution adapter. It deliberately does not rewrite frozen
campaign metadata or records. Its source hash and storage policy are saved as
a session addendum, because the existing collector hashes top-level modules.
Timing/RSS measurements from different storage policies must be distinguished.
"""
from datetime import datetime, timezone
import gc
import mmap
from pathlib import Path
import shutil
import tempfile
import uuid
import weakref

import cv2
import numpy as np
import psutil

from scripts.visibility_localization.backend import bind_upstream
from scripts.visibility_localization.core import file_hash
from ..artifacts import save_verified


def _dispose(mapping, path):
    mapping.close()
    Path(path).unlink(missing_ok=True)


class MappedCV:
    """Change only warpAffine destination allocation; forward other cv2 calls."""
    def __init__(self, scratch, *, threshold_bytes=256*1024**2, progress=print, event=None):
        self.scratch = Path(scratch).resolve()
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.threshold_bytes = threshold_bytes
        self.progress = progress
        self.event = event

    def _event(self, stage, **fields):
        if self.event is not None:
            self.event(dict(stage=stage, created_utc=datetime.now(timezone.utc).isoformat(),
                rss_bytes=psutil.Process().memory_info().rss,
                available_ram_bytes=psutil.virtual_memory().available, **fields))

    def __getattr__(self, name):
        return getattr(cv2, name)

    def warpAffine(self, image, matrix, dsize, **kwargs):
        shape = (int(dsize[1]), int(dsize[0]))+image.shape[2:]
        required = int(np.prod(shape))*image.dtype.itemsize
        if required < self.threshold_bytes:
            return cv2.warpAffine(image, matrix, dsize, **kwargs)
        if 'dst' in kwargs or min(shape[:2]) < 1:
            raise ValueError('Mapped rotation expects a positive shape and no explicit destination')
        if shutil.disk_usage(self.scratch).free < required+512*1024**2:
            raise RuntimeError(f'Rotation needs {required/1024**3:.2f} GiB of local disk plus 512 MiB reserve')
        self._event('rotation_begin', shape=list(shape), destination_bytes=required)
        if self.progress is not None:
            self.progress(f'Rotation: file-backed destination {shape}, {required/1024**3:.2f} GiB; '
                          f'RSS={psutil.Process().memory_info().rss/1024**3:.2f} GiB')
        with tempfile.NamedTemporaryFile(prefix='rotation-', suffix='.dat', dir=self.scratch,
                                         delete=False) as file:
            path = Path(file.name)
        destination = None
        try:
            destination = np.memmap(path, mode='w+', dtype=image.dtype, shape=shape)
            result = cv2.warpAffine(image, matrix, dsize, dst=destination, **kwargs)
            if not np.shares_memory(result, destination):
                raise RuntimeError('OpenCV did not use the supplied file-backed destination')
            destination.flush()
            # On Linux, drop clean mapped pages after the rotation. Accessing
            # crops later faults pages back in; pixel values are unchanged.
            if hasattr(destination._mmap, 'madvise') and hasattr(mmap, 'MADV_DONTNEED'):
                destination._mmap.madvise(mmap.MADV_DONTNEED)
            self._event('rotation_end', shape=list(shape), destination_bytes=required)
            weakref.finalize(destination, _dispose, destination._mmap, path)
            if self.progress is not None:
                self.progress('Rotation: completed and flushed to local disk')
            return destination
        except BaseException:
            if destination is not None:
                destination._mmap.close()
            path.unlink(missing_ok=True)
            raise


def enable_mapped_rotation(backend, output, scratch, *, progress=print):
    """Install after backend initialization, before run_collection.

    Keep scratch on the local Colab disk, not the source/Drive tree. After an
    abrupt kernel death an orphan file may remain; use a fresh scratch directory
    or remove only the adapter's old rotation files once no process uses them.
    """
    output, scratch = Path(output).resolve(), Path(scratch).resolve()
    if scratch == output or scratch.is_relative_to(output) or output.is_relative_to(scratch):
        raise ValueError('Keep temporary rotation buffers separate from persistent results')
    installed = getattr(backend, '_mapped_rotation_adapter', None)
    if installed is not None:
        if installed['output'] != str(output):
            raise ValueError('Rotation adapter belongs to another OUTPUT; initialize a fresh backend')
        return installed
    backend.release_reference()
    gc.collect()
    original = backend.avl.dumpRotateImage
    session_id = uuid.uuid4().hex
    events_dir = output/'sessions'/('memory-events-'+session_id)
    def record_event(value):
        save_verified(events_dir/(uuid.uuid4().hex+'.json'), value)
    proxy = MappedCV(scratch, progress=progress, event=record_event)
    bound = bind_upstream(original, cv2=proxy)
    info = dict(adapter='file-backed-warpAffine-destination-v1',
        created_utc=datetime.now(timezone.utc).isoformat(), output=str(output), scratch=str(scratch),
        parent_campaign_sha256=file_hash(output/'campaign.json') if (output/'campaign.json').exists() else None,
        memory_events=str(events_dir.relative_to(output)),
        source_sha256=file_hash(__file__), threshold_bytes=proxy.threshold_bytes,
        upstream_rotation='original function body; same matrix, flags, border and image size',
        limitation='Full original map still occupies RAM; no guaranteed upper RAM bound.',
        profiling_storage_policy='file_backed_rotation; distinguish from earlier in-memory sessions')
    # This is a new execution-session record, not a mutation of campaign.json.
    save_verified(output/'sessions'/('memory-adapter-'+session_id+'.json'), info)
    backend.avl.dumpRotateImage = bound
    backend._mapped_rotation_adapter = info
    if progress is not None:
        progress('Enabled local file-backed map rotation; existing attempt records are unchanged.')
    return info
