// Explicit --observe opens a bounded read-only session on the wired G1.
const {chromium}=require('playwright'), assert=require('node:assert/strict')
const out=process.argv[2]
;(async()=>{
 const browser=await chromium.launch()
 try{
  const p=await browser.newPage({viewport:{width:1470,height:980},locale:'zh-CN'})
  const errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  p.on('response',r=>{if(r.status()>=400)errors.push(r.url()+' '+r.status())})
  await p.goto('http://127.0.0.1:7860/')
  await p.getByRole('button',{name:'真机测试'}).click()
  await p.waitForSelector('.rt-options')
  const start=p.getByRole('button',{name:'开始只读测试'})
  if(process.argv.includes('--observe')){
   assert(await start.isDisabled())
   await p.locator('.rt-options select').last().selectOption('30')
   await p.locator('.rt-check input').check()
   const accepted=p.waitForResponse(r=>r.url().endsWith('/api/v1/runtime')&&r.request().method()==='POST')
   await start.click()
   const response=await accepted
   if(!response.ok())throw Error(await response.text())
   const s=await response.json()
   console.log('session',s.id)
   await p.waitForSelector('.rt-stop')
   await p.waitForSelector('.rt-plot',{timeout:220000})
   await p.waitForFunction(()=>document.querySelector('.rt-cam img')?.naturalWidth===1152)
   await p.screenshot({path:out+'/live.png',fullPage:true})
   console.log('live image and predictions')
   if(process.argv.includes('--stop'))await p.locator('.rt-stop').click()
  }
  await p.waitForSelector('.rt-replay',{timeout:51000})
  await p.getByLabel('预测回放').press('Home')
  await p.waitForFunction(()=>document.querySelector('.rt-replay').textContent.includes('1 /'))
  await p.getByLabel('选择关节').selectOption('7')
  await p.waitForFunction(()=>document.querySelectorAll('.runtime canvas').length===2)
  await p.getByLabel('轨迹步').press('End')
  await p.waitForTimeout(650)
  await p.screenshot({path:out+'/replay.png',fullPage:true})
  await p.setViewportSize({width:390,height:910})
  await p.waitForTimeout(400)
  await p.screenshot({path:out+'/mobile.png',fullPage:true})
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth))
  assert.deepEqual(errors,[])
  console.log('PASS replay, plots, mobile, no errors')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
