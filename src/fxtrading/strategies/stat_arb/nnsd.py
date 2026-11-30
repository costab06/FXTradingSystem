"""nnsd REST/shared-file/TCP callback adapter, based on NNSDClient.R.

Use a trusted private network and a dedicated network ID per model.
"""
import json
import socket
import time
from pathlib import Path
from uuid import uuid4
import httpx
import numpy as np
import pandas as pd

BUFFER = 8192


def read_exact(conn, size):
    data = bytearray()
    while len(data) < size:
        chunk = conn.recv(size - len(data))
        if not chunk:
            raise EOFError("Incomplete nnsd callback")
        data.extend(chunk)
    return bytes(data)


class NNSDRegressor:
    def __init__(self, net_id=1, mount_point="/opt/neural/data",
                 url="http://127.0.0.1:8081", hidden=(8, 4), timeout=600,
                 bind_host="127.0.0.1"):
        self.net_id, self.mount = int(net_id), Path(mount_point)
        self.url, self.hidden, self.timeout = url.rstrip("/"), tuple(hidden), timeout
        self.bind_host = bind_host
        self.fitted = False

    def _request(self, operation, body):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind((self.bind_host, 0))
            listener.listen()
            body = dict(body, callbackPort=listener.getsockname()[1])
            with httpx.Client(timeout=30, trust_env=False) as client:
                response = client.post(f"{self.url}/api/networks/{self.net_id}/{operation}", json=body)
                response.raise_for_status()
                if int(response.json().get("ccode", 0)):
                    raise RuntimeError("nnsd rejected request")
                deadline = time.monotonic() + self.timeout
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("nnsd completion not confirmed")
                    listener.settimeout(remaining)
                    conn, _ = listener.accept()
                    with conn:
                        conn.settimeout(remaining)
                        packet = json.loads(read_exact(conn, BUFFER).split(b"\\x00", 1)[0])
                        ack = json.dumps(dict(netID=0, packetType=0, ccode=0, status="ack")).encode()
                        conn.sendall(ack.ljust(BUFFER, b"\\x00"))
                    if packet.get("packetType") == 107:
                        raise RuntimeError(packet.get("status", "nnsd error"))
                    if packet.get("packetType") == 108:
                        return packet

    def fit(self, x, y):
        self.fitted = False
        self.columns = list(x.columns)
        self.minimum = x.min()
        self.span = (x.max() - self.minimum).replace(0, 1)
        self.ymin = float(y.min())
        self.yspan = float(y.max() - y.min()) or 1.
        neurons = [len(self.columns), *self.hidden, 1]
        if len(neurons) > 8 or any(n <= 0 for n in neurons):
            raise ValueError("Invalid network architecture")
        self.prefix = f"fx_net{self.net_id}_{uuid4().hex}"
        frame = (x - self.minimum) / self.span
        frame = frame.assign(target=(y - self.ymin) / self.yspan)
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Non-finite training data")
        self.mount.mkdir(parents=True, exist_ok=True)
        frame.to_csv(self.mount / (self.prefix + "_train.csv"), index=False)
        self._request("train", dict(layers=len(neurons), neurons=neurons+[0]*(8-len(neurons)),
            learningRate=.01, momentum=.9, trainingTolerance=.001,
            trainingSuccessPercentage=95., activationFunction=0, trainingTimeout=0,
            weightDecay=0., useAdam=0, adamBeta1=.9, adamBeta2=.999, adamEpsilon=1e-8,
            mtxfile="/"+self.prefix+".mtx", infile="/"+self.prefix+"_train.csv",
            stsfile="/"+self.prefix+"_train.sts", inputFileHasHeader=1,
            groundTruthFirst=0, categoricalOutput=0))
        if not (self.mount / (self.prefix+".mtx")).is_file():
            raise RuntimeError("nnsd weight file missing")
        self.fitted = True
        return self

    def predict(self, x):
        if not self.fitted:
            raise RuntimeError("Fit model first")
        if list(x.columns) != self.columns:
            raise ValueError("Feature schema mismatch")
        frame = (x - self.minimum) / self.span
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Non-finite inference data")
        run = self.prefix + "_" + uuid4().hex
        frame.to_csv(self.mount / (run+"_run.csv"), index=False)
        self._request("run", dict(mtxfile="/"+self.prefix+".mtx",
            infile="/"+run+"_run.csv", outfile="/"+run+"_out.csv",
            inputFileHasHeader=1, groundTruthFirst=0))
        out = pd.read_csv(self.mount / (run+"_out.csv"))["Output0"].to_numpy(dtype=float)
        if len(out) != len(x) or not np.isfinite(out).all():
            raise RuntimeError("Invalid nnsd prediction output")
        return out*self.yspan+self.ymin
