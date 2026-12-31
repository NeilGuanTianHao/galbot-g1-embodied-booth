from websockets.sync.client import connect
import struct,time,io,statistics
from PIL import Image
with connect('ws://127.0.0.1:18104/g1',origin='http://127.0.0.1:8765',proxy=None) as w:
    start=time.monotonic()
    values=[]
    while len(values)<60 and time.monotonic()-start<25:
        w.send('next')
        data=w.recv(timeout=4)
        if isinstance(data,str):
            time.sleep(.1)
            continue
        seq,skew=struct.unpack_from('!If',data)
        im=Image.open(io.BytesIO(data[8:]))
        assert im.size==(1920,480) and skew<=20
        im.verify()
        values.append((time.monotonic(),seq,skew,len(data)))
    assert len(values)==60,len(values)
    print('startup',values[0][0]-start,'fps',59/(values[-1][0]-values[0][0]),'max skew',max(x[2] for x in values),'mean bytes',statistics.mean(x[3] for x in values))
