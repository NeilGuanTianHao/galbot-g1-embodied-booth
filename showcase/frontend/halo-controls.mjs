import {chromium} from 'playwright'
import assert from 'node:assert/strict'
const browser=await chromium.launch({channel:"chrome"})
const url="http://127.0.0.1:8766"
try{
 const p=await browser.newPage()
 await p.request.post(url+"/api/v1/halo/mode?auto=false"); await p.goto(url+"/operator?halo")
 await p.locator("select").selectOption("mock")
 await p.locator("[type=checkbox]").check()
 await p.waitForTimeout(1000)
 await p.locator("textarea").fill("Bring me five red tigers")
 await p.getByText("提交",{exact:true}).click()
 await p.getByText("取消任务",{exact:true}).click()
 await p.getByText(/CANCELLED/).waitFor()
 await p.reload()
 await p.getByText(/CANCELLED/).waitFor()
 await p.locator("[type=checkbox]").uncheck()
 await p.waitForTimeout(1000)
 const s=await(await p.request.get(url+"/api/v1/halo")).json()
 assert(!s.auto&&s.turn.status==="cancelled"&&s.turn.items.length===5)
 console.log("PASS automatic mock, cancel, reload, manual reset")
}finally{await browser.close()}

