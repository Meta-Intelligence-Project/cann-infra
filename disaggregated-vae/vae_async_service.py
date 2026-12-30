"""Out-of-process Async VAE Parallel Service for Causal-Cosmos3 on Ascend 910C.

Eliminates torch_npu per-process C++ task-queue serialization and Python GIL contention
by executing Wan VAE encoding in dedicated OS process(es) pinned to companion NPU(s),
communicating via zero-copy POSIX shared memory + Unix domain sockets.

Supports arbitrary N_vae : N_dit topologies (e.g., 1:1 8v8d or 1:2 4v8d).
"""

from __future__ import annotations

import os
import pickle
import socket
import struct
import sys
import threading
import time
from multiprocessing import shared_memory

import numpy as np
import torch


def _send_msg(sock: socket.socket, obj) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(mv[got:], n - got)
        if chunk == 0:
            raise EOFError("VAE server socket closed")
        got += chunk
    return bytes(buf)


def _recv_msg(sock: socket.socket):
    (length,) = struct.unpack("!I", _recv_exact(sock, 4))
    return pickle.loads(_recv_exact(sock, length))


def run_vae_server(sock_path: str, vae_path: str, device_id: int, dtype_str: str = "bfloat16"):
    """Standalone OS process hosting one frozen Cosmos3VideoVAE on npu:{device_id}."""
    import torch_npu  # noqa: F401
    from veomni.models.diffusers.causal_cosmos3.cosmos3_core.vae import Cosmos3VideoVAE

    torch.npu.set_device(device_id)
    dev = torch.device(f"npu:{device_id}")
    dtype = getattr(torch, dtype_str)
    vae = Cosmos3VideoVAE(vae_path, device=dev, dtype=dtype, output_device=dev)
    vae.eval().requires_grad_(False)

    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(16)

    # Serialize NPU execution across multiple client ranks sharing this VAE NPU (1:2 / 1:M)
    npu_lock = threading.Lock()
    shm_cache: dict[str, shared_memory.SharedMemory] = {}

    def _get_shm(name: str) -> shared_memory.SharedMemory:
        s = shm_cache.get(name)
        if s is None:
            s = shared_memory.SharedMemory(name=name)
            shm_cache[name] = s
        return s

    def _handle_client(conn: socket.socket):
        try:
            while True:
                req = _recv_msg(conn)
                cmd = req.get("cmd")
                if cmd == "shutdown":
                    _send_msg(conn, {"ok": True})
                    return
                if cmd == "encode":
                    in_shm_name = req["in_shm"]
                    out_shm_name = req["out_shm"]
                    shapes = req["shapes"]
                    offsets = req["offsets"]

                    in_shm = _get_shm(in_shm_name)
                    out_shm = _get_shm(out_shm_name)

                    # Zero-copy views into shared memory
                    in_buf = np.ndarray((in_shm.size,), dtype=np.uint8, buffer=in_shm.buf)
                    vids = []
                    for sh, off in zip(shapes, offsets):
                        nbytes = int(np.prod(sh))
                        arr = in_buf[off : off + nbytes].reshape(sh)
                        vids.append(torch.from_numpy(arr))

                    with npu_lock:
                        torch.npu.set_device(device_id)
                        with torch.no_grad():
                            samples = [{"video": v} for v in vids]
                            encoded = vae.encode_pack(samples)
                            lat_list = [e["video_latents"] for e in encoded]
                            # Stack identical shapes or copy individually to CPU
                            out_shapes = []
                            out_offsets = []
                            out_buf = np.ndarray((out_shm.size // 4,), dtype=np.float32, buffer=out_shm.buf)
                            cur_elems = 0
                            # Single batched D2H if all latents have same shape
                            if len(lat_list) > 1 and all(x.shape == lat_list[0].shape for x in lat_list):
                                stacked_cpu = torch.stack(lat_list, dim=0).cpu().numpy()
                                tot = stacked_cpu.size
                                out_buf[:tot] = stacked_cpu.reshape(-1)
                                elem_per = lat_list[0].numel()
                                for i, x in enumerate(lat_list):
                                    out_shapes.append(tuple(x.shape))
                                    out_offsets.append(i * elem_per)
                            else:
                                for x in lat_list:
                                    arr = x.cpu().numpy().reshape(-1)
                                    out_shapes.append(tuple(x.shape))
                                    out_offsets.append(cur_elems)
                                    out_buf[cur_elems : cur_elems + arr.size] = arr
                                    cur_elems += arr.size

                    _send_msg(conn, {"ok": True, "shapes": out_shapes, "offsets": out_offsets})
        except EOFError:
            pass
        finally:
            conn.close()

    print(f"[VAE Server] Ready on {sock_path} (npu:{device_id}, dtype={dtype_str})", flush=True)
    while True:
        conn, _ = srv.accept()
        t = threading.Thread(target=_handle_client, args=(conn,), daemon=True)
        t.start()


class AsyncVAEProcessClient:
    """Per-rank client communicating with an out-of-process VAE server over Unix socket + POSIX shm."""

    def __init__(self, sock_path: str, dit_device: torch.device, in_mb: int = 256, out_mb: int = 32):
        self.sock_path = sock_path
        self.dit_device = dit_device
        pid = os.getpid()
        self._in_shm = shared_memory.SharedMemory(create=True, size=in_mb * 1024 * 1024, name=f"c3_vin_{pid}_{id(self)}")
        self._out_shm = shared_memory.SharedMemory(create=True, size=out_mb * 1024 * 1024, name=f"c3_vout_{pid}_{id(self)}")
        self._in_buf = np.ndarray((self._in_shm.size,), dtype=np.uint8, buffer=self._in_shm.buf)
        self._out_buf = np.ndarray((self._out_shm.size // 4,), dtype=np.float32, buffer=self._out_shm.buf)

        # Wait up to 60s for server socket to become ready
        deadline = time.time() + 60.0
        self._sock = None
        while time.time() < deadline:
            if os.path.exists(sock_path):
                try:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.connect(sock_path)
                    self._sock = s
                    break
                except OSError:
                    s.close()
            time.sleep(0.1)
        if self._sock is None:
            raise RuntimeError(f"Timed out connecting to VAE server socket: {sock_path}")

    def encode_samples_async_send(self, samples: list[dict]) -> list[dict]:
        """Write raw uint8 videos into shared memory and send encode request (non-blocking wrt VAE compute)."""
        shapes = []
        offsets = []
        cur = 0
        meta_samples = []
        for s in samples:
            v = s["video"]
            if v.device.type != "cpu":
                v = v.cpu()
            arr = v.contiguous().numpy().reshape(-1)
            n = arr.size
            if cur + n > self._in_buf.size:
                raise RuntimeError(f"VAE input shm overflow: need {cur + n}, have {self._in_buf.size}")
            self._in_buf[cur : cur + n] = arr
            shapes.append(tuple(v.shape))
            offsets.append(cur)
            cur += n
            meta_samples.append({k: val for k, val in s.items() if k != "video"})
        _send_msg(
            self._sock,
            {
                "cmd": "encode",
                "in_shm": self._in_shm.name,
                "out_shm": self._out_shm.name,
                "shapes": shapes,
                "offsets": offsets,
            },
        )
        return meta_samples

    def encode_samples_async_recv(self, meta_samples: list[dict]) -> list[dict]:
        """Wait for VAE server reply and transfer compact FP32 latents (~6.6MB) to dit_device."""
        resp = _recv_msg(self._sock)
        if not resp.get("ok"):
            raise RuntimeError(f"VAE server error: {resp}")
        shapes = resp["shapes"]
        offsets = resp["offsets"]
        # Single batched H2D copy when all latents share shape
        if len(shapes) > 1 and all(sh == shapes[0] for sh in shapes):
            elem_per = int(np.prod(shapes[0]))
            tot = elem_per * len(shapes)
            lat_cpu = torch.from_numpy(self._out_buf[:tot].reshape(len(shapes), *shapes[0]))
            lat_dev = lat_cpu.to(self.dit_device, non_blocking=True)
            for i, m in enumerate(meta_samples):
                m["video_latents"] = lat_dev[i]
        else:
            for m, sh, off in zip(meta_samples, shapes, offsets):
                n = int(np.prod(sh))
                lat_cpu = torch.from_numpy(self._out_buf[off : off + n].reshape(sh))
                m["video_latents"] = lat_cpu.to(self.dit_device, non_blocking=True)
        return meta_samples

    def close(self):
        if getattr(self, "_sock", None) is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        for attr in ("_in_shm", "_out_shm"):
            shm = getattr(self, attr, None)
            if shm is not None:
                try:
                    shm.close()
                    shm.unlink()
                except Exception:
                    pass
                setattr(self, attr, None)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--sock", required=True)
    p.add_argument("--vae-path", required=True)
    p.add_argument("--device-id", type=int, required=True)
    p.add_argument("--dtype", default="bfloat16")
    args = p.parse_args()
    run_vae_server(args.sock, args.vae_path, args.device_id, args.dtype)
