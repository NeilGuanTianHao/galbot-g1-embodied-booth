const {chromium}=require('playwright')
const fs=require('node:fs')
;(async()=>{
 const browser=await chromium.launch({headless:true})
 try{
 const page=await browser.newPage({viewport:{width:1440,height:1000},locale:'zh-CN'})
 const errors=[]
 page.on('pageerror',e=>{console.error(e);errors.push(e.message)})
 page.on('response',r=>{if(r.status()>=400)console.error(r.status(),r.url())})
 page.setDefaultTimeout(18000)
 await page.goto("http://127.0.0.1:7860")
 await page.getByText("实时连接").waitFor()
 console.log("SSE OK")
 for(let i=0;i<6;i++){
  await page.locator('nav button').nth(i).click()
  const name=['overview','datasets','center','monitor','experiments','models'][i]
  if(i===0)await page.locator('section.gpu').nth(1).waitFor()
  if(i===1){
   if(process.argv.includes('upload')){
    await page.locator('input[type=file]').first().setInputFiles({name:'browser-check.json',mimeType:'application/json',buffer:Buffer.from('{"fixture":true,"purpose":"web upload verification"}')})
    await page.getByRole("button",{name:"上传 · 1 个文件"}).click()
    await page.getByText('已提交校验').waitFor()
    await page.locator('button.dataset').filter({hasText:'browser-check'}).first().waitFor()
    console.log('browser upload PASS')
   }
   await page.locator('button.dataset').filter({hasText:'handover_doll'}).click()
   await page.locator('.cameras img').nth(3).waitFor()
   await page.locator('canvas').first().waitFor()
  }
  if(i===2){
   await page.locator('.form select').first().selectOption("fixture1")
   const check=page.getByRole('button',{name:'检查训练配置'})
   if(await check.isDisabled()){
     await page.getByText(/训练配置仅供查看/).waitFor()
     console.log("GPU isolation verified")
   }else{
     await check.click()
     await page.getByText('启动前确认').waitFor()
   }
  }
  if(i===3){
   const name=await page.locator('select option').allTextContents()
   const k=name.findIndex(s=>s.startsWith('G1 IO')&&!s.includes('↗'))
   if(k!==-1)await page.locator('select').first().selectOption({index:k})
   await page.locator('canvas').nth(4).waitFor()
  }
  if(i===4)await page.locator('canvas').first().waitFor()
  if(i===5)await page.getByText("π0.5 Base",{exact:true}).waitFor()
  await page.waitForTimeout(750)
  if(await page.locator("body").evaluate(el=>el.scrollWidth>window.innerWidth+5))throw Error("Overflow "+name)
  await page.screenshot({path:'reports/'+name+'.png',fullPage:true})
  console.log(name,'PASS')
 }
 await page.setViewportSize({width:390,height:844})
 await page.locator("nav button").first().click()
 await page.locator('section.gpu').nth(1).waitFor()
 await page.waitForTimeout(650)
 await page.screenshot({path:"reports/mobile.png",fullPage:true})
 if(await page.locator("body").evaluate(el=>el.scrollWidth>window.innerWidth+5))throw Error("Mobile overflow")
 if(errors.length)throw Error(JSON.stringify(errors))
 console.log("PASS")
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
