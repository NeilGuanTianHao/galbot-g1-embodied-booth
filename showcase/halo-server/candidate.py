"""Temporary, isolated MiniCPM comparison, no public listener."""
from transformers import AutoModel
from PIL import Image
import torch,time,json,statistics,sys
from pathlib import Path
from benchmark_cases import cases
m=AutoModel.from_pretrained('/root/minicpm_o/models/MiniCPM-o-4_5',local_files_only=True,trust_remote_code=True,attn_implementation='sdpa',torch_dtype=torch.bfloat16,init_audio=False,init_tts=False,init_vision=True).eval().cuda()
def chat(content):
    with torch.inference_mode():
        return m.chat(msgs=[dict(role="user",content=content)],max_new_tokens=80,do_sample=False,enable_thinking=False,max_slice_nums=1)
print(chat([Image.open(sys.argv[1]),"描述图中实际可见的玩偶。"]),flush=True)
rows=[]
for _ in range(3):
    for query,expected in cases:
        t=time.monotonic()
        try:got=json.loads(chat(["只输出JSON数组 [蓝色小牛数量,红色老虎数量,黄色小鸡数量]。非订单、取消、商品不明确输出[0,0,0]。以最后改口为准。\n"+query]))
        except Exception as e:got=type(e).__name__
        rows.append(dict(query=query,got=got,expected=expected,ok=got==expected,ms=round(1000*(time.monotonic()-t),2)))
ms=sorted(row['ms'] for row in rows)
Path('mini.json').write_text(json.dumps(dict(model='MiniCPM-o',correct=sum(x['ok'] for x in rows),total=len(rows),median=statistics.median(ms),p95=ms[-2],rows=rows)))
