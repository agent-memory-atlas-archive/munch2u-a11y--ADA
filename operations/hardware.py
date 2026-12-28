"""Local, read-only telemetry. Every channel must be real and readable."""
import ctypes as ct
import math
from pathlib import Path
import time

# Scale physical measurements before the encoder. No per-session lookahead.
SCALES = dict(gpu_W=100., gpu_C=100., gpu_busy_pct=100., gpu_MHz=2000.,
              cpu_Tctl_C=100., apu_W=50., process_cores=4., elapsed_s=1.)
TARGETS = ('gpu_W', 'gpu_C', 'gpu_busy_pct', 'gpu_MHz', 'cpu_Tctl_C', 'apu_W')


def sensor(chip, label, name):
    for d in sorted(Path('/sys/class/hwmon').glob('hwmon*')):
        if (d/'name').read_text().strip() == chip and (d/label).read_text().strip() == name:
            return d
    raise RuntimeError(f'No readable {chip} sensor with {label}={name}')


class Usage(ct.Structure):
    _fields_ = [('gpu', ct.c_uint), ('memory', ct.c_uint)]


class Sensors:
    def __init__(self, uuid):
        self.lib = ct.CDLL('libnvidia-ml.so.1')
        self.call('nvmlInit_v2')
        self.device = ct.c_void_p()
        self.uuid = 'GPU-' + str(uuid).removeprefix('GPU-')
        self.call('nvmlDeviceGetHandleByUUID', self.uuid.encode(), ct.byref(self.device))
        self.cpu = sensor('k10temp', 'temp1_label', 'Tctl')/'temp1_input'
        self.apu = sensor('amdgpu', 'power1_label', 'PPT')/'power1_input'
        self.last = (time.monotonic_ns(), time.process_time_ns())

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            raise RuntimeError(f'{name} failed with NVML code {code}. No replacement value was used.')

    def uint(self, what, *args):
        value = ct.c_uint()
        self.call('nvmlDeviceGet' + what, self.device, *args, ct.byref(value))
        return value.value

    def read(self):
        u = Usage()
        self.call('nvmlDeviceGetUtilizationRates', self.device, ct.byref(u))
        raw = dict(gpu_W=self.uint('PowerUsage') / 1000., gpu_C=self.uint('Temperature', 0),
                   gpu_busy_pct=u.gpu, gpu_MHz=self.uint('ClockInfo', 1),
                   cpu_Tctl_C=int(self.cpu.read_text()) / 1000., apu_W=int(self.apu.read_text()) / 1e6)
        t, proc = time.monotonic_ns(), time.process_time_ns()
        dt = t - self.last[0]
        raw.update(process_cores=(proc-self.last[1])/dt, elapsed_s=dt/1e9)
        self.last = t, proc
        if not all(math.isfinite(v) for v in raw.values()):
            raise ValueError('Nonfinite measurement')
        return dict(time_ns=time.time_ns(), monotonic_ns=t, raw=raw)

    def close(self):
        self.call('nvmlShutdown')
