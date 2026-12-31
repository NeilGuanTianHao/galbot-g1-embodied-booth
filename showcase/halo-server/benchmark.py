"""Independent interpretation benchmark. No task API."""
import json,time,statistics,urllib.request,sys
port,model=sys.argv[1:]
assert (port,model) in [('8011','qwen4'),('8012','minicpm-o')]
cases=[
('帮我拿一个蓝色小牛和一个黄色小鸡',[1,0,1]),
('Bring me two red tigers and a blue cow',[1,2,0]),
('不要小牛，换成一个红老虎',[0,1,0]),
('Cancel the order',[0,0,0]),
('我要一个玩偶',[0,0,0]),
('Can I have one yellow chick?',[0,0,1]),
('我不要了',[0,0,0]),
('蓝牛有几个？',[0,0,0])]
rows=[]
for _ in range(3):
    for query,expected in cases:
        start=time.monotonic()
        body=dict(model=model,messages=[dict(role='system',content='只输出JSON数组 [蓝色小牛数量,红色老虎数量,黄色小鸡数量]。非订单、取消、商品不明确输出[0,0,0]。以最后改口为准。'),dict(role='user',content=query)],temperature=0,max_tokens=80)
        if model=='qwen4':body.update(chat_template_kwargs={'enable_thinking':False})
        else:body.update(modalities=['text'])
        try:
            res=urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:'+port+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=12)
            answer=json.load(res)['choices'][0]['message']['content']
            got=json.loads(answer)
        except Exception as e:got=type(e).__name__
        rows.append(dict(query=query,got=got,expected=expected,ok=got==expected,ms=round(1000*(time.monotonic()-start),2)))
ms=sorted(row['ms'] for row in rows)
print(json.dumps(dict(model=model,correct=sum(x['ok'] for x in rows),total=len(rows),median=statistics.median(ms),p95=ms[-2],rows=rows)))
