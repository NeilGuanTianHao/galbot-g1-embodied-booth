// UI regression for browsers that provide a completion promise for scrolling.
const {chromium}=require("playwright")
const assert=require("node:assert/strict")
const fs=require("node:fs")
const base="http://127.0.0.1:7860/"
const pages=["overview","datasets","center","monitor","experiments","models","studio","runtime"]
const titles=["训练总览","数据集管理","训练中心","训练监控","实验与评估","模型管理","数据工作台","真机测试"]
const dir=process.argv[2]||"reports/nav-fix/current"
fs.mkdirSync(dir,{recursive:true})
;(async()=>{
 const browser=await chromium.launch()
 try{
 for(const [width,asyncScroll] of [[1440,false],[639,true],[390,true]]){
  const page=await browser.newPage({viewport:{width,height:940},locale:"zh-CN"})
  const errors=[]
  page.on("pageerror",e=>errors.push(e.message))
  page.on("response",r=>{if(r.status()>=400)errors.push(r.status()+" "+r.url())})
  if(asyncScroll)await page.addInitScript(()=>{
    const original=window.scrollTo.bind(window)
    window.scrollTo=(...args)=>{original(...args);return Promise.resolve()}
  })
  page.setDefaultTimeout(8000)
  await page.goto(base)
  const check=async i=>{
   await page.getByRole("heading",{name:titles[i],exact:true,level:1}).waitFor()
   await page.getByText("实时连接",{exact:true}).waitFor()
   assert.equal(await page.locator("nav [aria-current=page]").innerText(),titles[i])
   assert.equal(await page.locator("nav button").count(),pages.length)
   assert.ok(await page.locator("nav button").evaluateAll(bs=>bs.every(b=>b.getBoundingClientRect().left>=0 && b.getBoundingClientRect().right<=innerWidth)))
   if(i===0)await page.locator("section.gpu").nth(1).waitFor()
   if(i===1)await page.locator("button.dataset").first().waitFor()
   if(i===2)await page.locator(".form select").first().waitFor()
   if(i===3)await page.locator("canvas").nth(4).waitFor()
   if(i===4)await page.locator("canvas").first().waitFor()
   if(i===5)await page.getByText("π0.5 Base",{exact:true}).waitFor()
   if(await page.evaluate(()=>document.body.scrollWidth>innerWidth+3)){
    console.log('overflow details',await page.evaluate(()=>[...document.querySelectorAll('body *')].filter(e=>e.getBoundingClientRect().right>innerWidth+3&&!e.closest('.scroll')).slice(0,5).map(e=>[e.tagName,e.className,e.getBoundingClientRect().right])))
   }
   assert.ok(await page.locator("body").evaluate(el=>el.scrollWidth<=innerWidth+3),"overflow "+width+" "+pages[i])
   assert.deepEqual(errors,[])
  }
  for(const i of [1,2,3,4,5,6,7,0]){
   await page.getByRole("button",{name:titles[i],exact:true}).click()
   await page.waitForURL(base+"#"+pages[i])
   await check(i)
   if(width===1440||width===390&&i===0)await page.screenshot({path:dir+"/"+pages[i]+"-"+width+".png",fullPage:true})
   await page.reload()
   await check(i)
   console.log(width,asyncScroll?"async":"native",pages[i],"click/reload PASS")
  }
  await page.getByRole("button",{name:"查看监控",exact:true}).click()
  await check(3)
  assert.match(page.url(),/#monitor\/[a-z0-9]+$/)
  await page.reload()
  await check(3)
  await page.goBack()
  await check(0)
  await page.goForward()
  await check(3)
  console.log(width,"direct job, back, forward PASS")
  await page.close()
 }
 console.log("PASS")
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
