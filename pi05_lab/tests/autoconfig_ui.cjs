/* Live read-only sample and synthetic pressure reports. Never submit a training job. */
const {chromium}=require('playwright'),assert=require('node:assert/strict'),path=require('node:path')
;(async()=>{
 const b=await chromium.launch()
 try{
  const p=await b.newPage({viewport:{width:1480,height:1000}})
  const errors=[]
  p.setDefaultTimeout(100000)
  p.on('pageerror',e=>errors.push(e.message))
  p.on('response',r=>{if(r.status()>=400)errors.push(r.status()+' '+r.url())})
  p.on('request',r=>{if(r.method()==='POST'&&r.url().includes('/jobs'))errors.push("unexpected job request")})
  if(process.argv[3])await p.route('**/*',r=>{
   const u=new URL(r.request().url())
   if(u.pathname.startsWith('/api/'))return r.continue()
   return r.fulfill({path:path.join(process.argv[3],u.pathname==='/'?'index.html':u.pathname)})
  })
  const url='http://127.0.0.1:7860/'
  const btn=name=>p.getByRole('button',{name,exact:true})
  await p.goto(url+'#center')
  const intake = await (await p.request.get(url+'api/v1/autoconfig/intake')).json()
  if(intake?.issues?.length){
   await p.locator('.ac-intake summary').click()
   const links=p.locator('.ac-intake a')
   assert.equal(await links.count(),intake.issues.length)
   for (const [i,issue] of intake.issues.entries()){
   const link=links.nth(i)
   assert.equal(await link.getAttribute('href'),'#studio/'+issue.key)
   const [review]=await Promise.all([p.waitForEvent('popup'),link.click()])
   await review.waitForFunction(()=>{
    const canvases=[...document.querySelectorAll('.st-cams canvas')]
    return canvases.length===3 && canvases.every(c=>c.dataset.frame==='0')
   },undefined,{timeout:18000})
   assert.equal(await review.getByLabel('轨迹',{exact:true}).evaluate(el=>el.selectedIndex),issue.index)
   await review.close()
   console.log('PASS RAW status and correct three-view episode',issue.repo,issue.index)
   }
   await p.locator('.ac-intake summary').click()
  }
  await p.getByLabel('选择数据版本',{exact:true}).selectOption('history-2')
  await p.getByLabel('时间预算').selectOption('60')
  await btn('智能配置 AutoConfig').click()
  await p.getByText('有效训练窗口',{exact:true}).waitFor()
  const result=p.locator('.ac-result')
  assert.match(await result.innerText(),/152/)
  console.log((await result.innerText()).slice(0,510))
  await p.screenshot({path:path.join(process.argv[2],'autoconfig.png'),fullPage:true})
  await btn('应用推荐配置').click()
  const steps=Number(await p.getByLabel('训练步数',{exact:true}).inputValue())
  const warmup=Number(await p.getByLabel('Warmup Steps',{exact:true}).inputValue())
  assert(steps>warmup&&steps!==30)
  assert(await btn('检查训练配置').isDisabled())
  await p.getByLabel('训练步数',{exact:true}).fill('99')
  assert.equal(await p.getByLabel('训练步数',{exact:true}).inputValue(),'99')
  console.log('PASS apply, editable, read-only blocked',steps,warmup)
  await btn('Batch 压力测试').click()
  assert.equal(await p.getByLabel('测试数据').locator('option').count(),1)
  await btn('Batch 压力测试').click()
  const reports=await (await p.request.get(url+'api/v1/autoconfig')).json()
  const probe=reports.find(x=>x.kind==='probe'&&x.status==='completed')
  await p.getByLabel('推荐与压测记录').selectOption(probe.id)
  await p.getByText('实测样本/s').waitFor()
  await p.setViewportSize({width:390,height:940})
  assert.equal(await p.evaluate(()=>document.body.scrollWidth>innerWidth+3),false)
  console.log('PASS pressure report and mobile width')
  await p.setViewportSize({width:1440,height:940})
  for(const tab of ['overview','datasets','monitor','experiments','models','studio','center']){
   await p.goto(url+'#'+tab)
   await p.reload()
   await p.locator('h1').waitFor()
   await p.waitForTimeout(480)
   console.log(tab,await p.locator('h1').innerText())
  }
  assert.deepEqual(errors,[])
  console.log('PASS navigation')
 } finally {await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
