import io,struct,wave,math,json,os
from pathlib import Path
from playwright.sync_api import sync_playwright

def sample(hz):
    out=io.BytesIO()
    with wave.open(out,"wb") as w:
        w.setparams((1,2,16000,0,"NONE","not compressed"))
        w.writeframes(b"".join(struct.pack("<h",int(3000*math.sin(2*math.pi*hz*i/16000))) for i in range(16000)))
    return out.getvalue()

def pick(ans, freq):
    return {"name":ans, "mimeType":"audio/wav","buffer":sample(freq)}

with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,executable_path=os.environ.get("BROWSER_BIN"),args=["--no-sandbox"])
    page=browser.new_page(accept_downloads=True,viewport={"width":375,"height":740})
    requests=[]
    page.on("request",lambda r:requests.append(r.url))
    page.goto(Path("tools/s1_blind_listen.html").resolve().as_uri())
    assert page.locator("#notice").text_content()=="파일 선택 전"
    page.locator("#files").set_input_files([pick("ref01-text02-teacher.wav",180),pick("ref01-text02-round14.wav",250),
                                           pick("ref01-text04-teacher.wav",180),pick("ref01-text04-round14.wav",250)])
    assert page.locator("#notice").text_content()=="2쌍 준비 완료"
    assert page.locator("#index").text_content()=="1 / 2번째 비교"
    page.wait_for_function("Number.isFinite(document.getElementById('a').duration)")
    page.locator("#a").evaluate("(a)=>{a.currentTime=.42}")
    page.locator("#marka").click()
    assert page.locator("#ma").text_content()=="0.42초"
    page.locator("#clearb").click()
    assert page.locator("#mb").text_content()=="잡음 없음으로 표시"
    page.locator("#next").click()
    assert page.locator("#index").text_content()=="2 / 2번째 비교"
    page.locator("#prev").click()
    assert page.locator("#ma").text_content()=="0.42초"
    with page.expect_download() as dl:
        page.locator("#save").click()
    event=dl.value
    assert event.suggested_filename=="tts-listening-marks.json"
    payload=json.loads(event.path().read_text())
    assert payload["pairs"][0]["arms"][0]["mark_seconds"]==[.42]
    assert payload["pairs"][0]["arms"][1]["explicit_no_artifact"]
    assert not any(x.startswith(("http:","https:")) for x in requests)
    browser.close()
print("Mobile viewport upload, metadata, seek/mark, navigation, offline JSON download verified")
