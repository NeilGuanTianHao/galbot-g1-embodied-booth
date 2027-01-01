// Live read-only browser test. Cancel the final dialog and deny all mutations at the network boundary.
const {chromium}=require('playwright'),assert=require('node:assert/strict')
;(async()=>{
 const b=await chromium.launch()
 try {
  const p=await b.newPage({viewport:{width:1480,height:1060}})
  const fail=[]
  p.setDefaultTimeout(10000)
  await p.route('**/*',route=>{
    if(route.request().method()!=='GET'){fail.push('unexpected write');return route.abort()}
    return route.continue()
  })
  p.on('pageerror',e=>fail.push(e.message))
  const root='http://127.0.0.1:7860/'
  const cat=await (await p.request.get(root+'api/v1/studio/catalog')).json()
  const ok=cat.captures.filter(c=>c.source==='mcap').flatMap(c=>c.episodes).filter(e=>e.review.status==='approved'&&e.review.result==='success'&&e.publish_block==='')
  const count=ok.filter(e=>!e.publish_check).length
  const btn=name=>p.getByRole('button',{name,exact:true})
  const verify=n=>p.getByText('已选 '+n+' 条 ·').first().waitFor()
  await p.goto(root+'#studio')
  await btn('数据集发布').click()
  await verify(count)
  assert.equal(p.url(),root+'#studio/publish')
  await p.reload()
  await verify(count)
  await p.screenshot({path:process.argv[2]+'/publish.png',fullPage:true})
  const submit=btn('发布训练数据集')
  assert(await submit.isDisabled())
  await btn('清空选择').click()
  await verify(0)
  await btn('全选常规轨迹').click()
  await verify(count)
  const opt=p.locator('.st-warning input[type=checkbox]').first()
  if(ok.length>count){
   await opt.check();await verify(count+1)
   await opt.uncheck();await verify(count)
  }
  await p.getByLabel('数据来源').selectOption('ebp')
  assert(await submit.isDisabled())
  await p.getByLabel('数据来源').selectOption('mcap')
  await verify(count)
  const confirm=p.locator('fieldset input[type=checkbox]')
  assert(await confirm.isDisabled())
  for(const k of ['control','frame','units','gripper','source'])await p.locator('input[name='+k+']').fill('隔离界面测试 · 不提交')
  await confirm.check()
  assert(await submit.isEnabled())
  await p.locator('.st-list input').first().uncheck()
  assert(await submit.isDisabled())
  await confirm.check()
  const dialog=p.waitForEvent('dialog').then(async d=>{await d.dismiss();return d.message()})
  await submit.click()
  assert((await dialog).includes('发布 '+(count-1)+' 条'))
  await btn('RAW 与审核').click()
  await p.getByText('采集轨迹',{exact:true}).first().waitFor()
  assert.deepEqual(fail,[])
  console.log('PASS',count,'regular',ok.length-count,'manual; source switch, confirmation, revision, cancel, RAW; zero mutations')
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
