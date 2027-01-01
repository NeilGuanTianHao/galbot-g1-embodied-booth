// Read-only production smoke, then browser-only fixtures. Never submit a job.
const {chromium}=require("playwright")
const assert=require("node:assert/strict")
const fs=require("node:fs")
const base="http://127.0.0.1:7860/"
const out="reports/validation-ui"
async function main(){
 fs.mkdirSync(out,{recursive:true})
 const browser=await chromium.launch({channel:"chrome",headless:true})
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1050}})
  const errors=[]
  page.on('pageerror',e=>errors.push(String(e)))
  page.setDefaultTimeout(12000)
  const jobs=await (await page.request.get(base+'api/v1/jobs')).json()
  const j=jobs.find(x=>x.config.name.startsWith('GRASP V1'))
  assert(j?.guard?.historical)
  await page.route("**/api/v1/**",route=>route.request().method()==="GET"?route.continue():route.abort())
  await page.goto(base+"#monitor/"+j.id)
  const v=page.locator('section.validation')
  await v.locator("canvas").waitFor()
  await page.getByText("实时连接",{exact:true}).waitFor()
  assert.match(await v.innerText(),/疑似过拟合/)
  assert((await v.innerText()).includes(j.guard.best_loss.toFixed(6)))
  assert((await v.innerText()).includes(j.guard.loss.toFixed(6)))
  await page.screenshot({path:out+"/grasp-v1.png"})
  console.log("PASS real validation replay + chart")
  await page.goto(base+"#center")
  const settings=page.locator(".protection")
  await settings.waitFor()
  const stop=settings.getByRole("checkbox",{name:"Early Stopping"})
  const best=settings.getByRole("checkbox",{name:/Best Checkpoint/})
  assert(await stop.isChecked()&&await best.isChecked())
  await settings.getByLabel("早停次数").fill("5")
  await stop.uncheck()
  await best.uncheck()
  assert(await stop.isDisabled())
  await best.check()
  await stop.check()
  await settings.screenshot({path:out+"/settings.png"})
  console.log("PASS controls + safety interlock")
  await page.goto(base+"#models")
  await page.locator(".model-show").first().click()
  await page.locator("dialog[open]").waitFor()
  await page.keyboard.press('Escape')
  console.log("PASS existing model detail")
  // The following is isolated to this browser page. No production data changes.
  const demo={...j,status:"running",config:{...j.config,early_stopping:true,patience:3,save_best:true},
    validating:{step:105,count:3,total:12,mean:0.012},guard:{...j.guard,historical:false},best:{step:99}}
  await page.route("**/api/v1/jobs",route=>route.fulfill({json:[demo]}))
  await page.goto(base+"#monitor/"+j.id)
  await v.getByText(/临时均值 0.012000/).waitFor()
  demo.stop_reason="early_stop"
  demo.status="stopped"
  delete demo.validating
  await v.getByText(/保留停止点及最佳快照/).waitFor()
  assert.equal(await v.getByText(/临时均值/).count(),0)
  console.log("PASS browser fixture progress to early stop")
  assert.deepEqual(errors,[])
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
