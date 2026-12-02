"""Durable case checkpoints and a process-wide single-worker lock."""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import uuid


def utc_now(): return datetime.now(timezone.utc).isoformat()
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def json_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def load(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_json(path, value):
    """Only a complete, fsynced JSON file becomes the authoritative checkpoint."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    with temporary.open('w',encoding='utf-8',newline='\n') as handle:
        json.dump(value,handle,ensure_ascii=False,indent=2,allow_nan=False)
        handle.write('\n');handle.flush();os.fsync(handle.fileno())
    os.replace(temporary,path)


@contextmanager
def worker_lock(root):
    """Kernel locks disappear on process exit; an old PID file cannot deadlock a resume."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    path=root/'worker.lock'
    with path.open('a+b') as handle:
        handle.seek(0,os.SEEK_END)
        if not handle.tell(): handle.write(b'0');handle.flush()
        handle.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Another worker owns this campaign; do not start a duplicate') from exc
        try:
            atomic_json(root/'worker_identity.json',{'pid':os.getpid(),'started_utc':utc_now()})
            yield
        finally:
            handle.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


class Store:
    def __init__(self,root):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self._event_lock=threading.Lock()

    def event(self,kind,**fields):
        line=json.dumps({'time_utc':utc_now(),'event':kind,**fields},ensure_ascii=False,allow_nan=False)
        with self._event_lock:
            path=self.root/'events.jsonl'
            # A killed writer may leave a partial final event. Isolate it from
            # new events; case terminal.json files, never this log, are truth.
            prefix=''
            if path.exists() and path.stat().st_size:
                with path.open('rb') as reader:
                    reader.seek(-1,os.SEEK_END)
                    if reader.read(1)!=b'\n': prefix='\n'
            with path.open('a',encoding='utf-8',newline='\n') as handle:
                handle.write(prefix+line+'\n');handle.flush();os.fsync(handle.fileno())

    def task_dir(self,case_id):
        if not case_id or Path(case_id).name!=case_id or case_id in {'.','..'}:
            raise ValueError('Invalid case ID')
        target=(self.root/'tasks'/case_id).resolve()
        if self.root not in target.parents: raise ValueError('Task escaped campaign')
        return target

    def commit(self,case_id,fingerprint,record,audit=None,receipts=()):
        path=self.task_dir(case_id)/'terminal.json'
        value={'schema_version':1,'case_id':case_id,'case_fingerprint':fingerprint,
               'committed_utc':utc_now(),'record':record,'audit':audit,'receipts':list(receipts)}
        if path.exists():
            old=self.read(case_id,fingerprint)
            if old['record']!=record or old['audit']!=audit: raise ValueError('Refusing changed terminal record')
            return old
        atomic_json(path,value)
        return value

    def read(self,case_id,fingerprint):
        path=self.task_dir(case_id)/'terminal.json'
        if not path.exists(): return None
        value=load(path)
        if value.get('case_id')!=case_id or value.get('case_fingerprint')!=fingerprint:
            raise ValueError('Changed task/input/method fingerprint: '+case_id)
        if not value.get('record',{}).get('terminal'):
            raise ValueError('Nonterminal record in terminal checkpoint: '+case_id)
        for receipt in value.get('receipts',[]):
            if digest(receipt['path'])!=receipt['sha256']:
                raise ValueError('Completed execution evidence changed: '+receipt['path'])
        return value

    def receipt(self,path): return {'path':str(Path(path).resolve()),'sha256':digest(path)}
