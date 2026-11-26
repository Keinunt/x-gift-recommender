"""X 계정 기반 선물 추천기 (Streamlit)

- X API v2 (Bearer Token)로 공개 게시물 수집
- Claude로 취향 분석 → 선물 추천
"""
import hashlib
import json
import os
import re
import tempfile
import threading
import time
import urllib.parse
import uuid

import requests
import streamlit as st
from anthropic import Anthropic

X_API = "https://api.x.com/2"
MODEL = "claude-sonnet-5-5"

st.set_page_config(page_title="X 선물 추천기", page_icon="🎁", layout="centered")


# ---------- 공통 유틸 ----------
def secret(name: str) -> str:
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""


def parse_json(text: str):
    """LLM 응답에서 JSON 블록만 추출."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    raw = m.group(1) if m else text
    start = min([i for i in (raw.find("{"), raw.find("[")) if i != -1], default=0)
    return json.loads(raw[start:])


def normalize_handle(raw: str) -> str:
    """'@abc', 'x.com/abc', 'https://twitter.com/abc?s=20' 등을 'abc'로."""
    s = raw.strip()
    m = re.search(r"(?:x|twitter)\.com/([A-Za-z0-9_]{1,15})", s)
    if m:
        return m.group(1)
    return s.lstrip("@").strip()


def clean_token(raw: str) -> str:
    t = raw.strip().strip('"').strip("'")
    if t.lower().startswith("bearer "):
        t = t[7:].strip()
    return t


def x_get(url, headers, params, what):
    """5xx는 재시도 후 api.twitter.com으로도 시도. 실패 시 진단 정보를 에러에 담는다."""
    import time
    alt = url.replace("https://api.x.com/", "https://api.twitter.com/")
    r = None
    for target in (url, alt):
        for attempt in range(2):
            r = requests.get(target, headers=headers, params=params, timeout=20)
            if r.status_code < 500:
                break
            time.sleep(1.5 * (attempt + 1))
        if r.status_code < 500:
            break
    if r.status_code != 200:
        hint = {
            401: "토큰이 잘못됐어요. Bearer Token을 다시 복사해 보세요.",
            402: "크레딧이 부족해요. console.x.com → Billing에서 충전하세요.",
            403: "권한/크레딧 문제일 수 있어요. 콘솔에서 앱 상태와 크레딧을 확인하세요.",
            429: "요청 한도 초과예요. 잠시 후 다시 시도하세요.",
        }.get(r.status_code, "X 서버 쪽 오류일 수 있어요." if r.status_code >= 500 else "")
        tok = headers.get("Authorization", "").replace("Bearer ", "")
        diag = (f"[진단] 토큰 길이 {len(tok)}자, 시작 {tok[:4]!r} / "
                f"server={r.headers.get('server', '-')}, "
                f"content-type={r.headers.get('content-type', '-')}, "
                f"x-transaction-id={r.headers.get('x-transaction-id', '-')}, "
                f"cf-ray={r.headers.get('cf-ray', '-')}")
        body = r.text[:300] or "(응답 본문 없음)"
        raise RuntimeError(f"{what} 실패 ({r.status_code}) {hint}\n{body}\n{diag}")
    return r


# ---------- X 수집 ----------
def fetch_x_raw(handle: str, max_posts: int, include_replies: bool, _token: str):
    """핸들의 프로필 + 최근 게시물 (X API 호출)."""
    headers = {"Authorization": f"Bearer {_token}"}

    r = x_get(
        f"{X_API}/users/by/username/{handle}",
        headers,
        {
            "user.fields": "description,location,public_metrics,protected",
            "expansions": "pinned_tweet_id",
            "tweet.fields": "text",
        },
        "사용자 조회",
    )
    body = r.json()
    if "data" not in body:
        raise RuntimeError(f"계정을 찾을 수 없어요: {body.get('errors', body)}")
    user = body["data"]
    if user.get("protected"):
        raise RuntimeError("비공개 계정이라 게시물을 읽을 수 없어요.")
    pinned = [t["text"] for t in body.get("includes", {}).get("tweets", [])]
    pinned_posts = [{"id": t["id"], "date": "", "kind": "고정", "text": t["text"]}
                    for t in body.get("includes", {}).get("tweets", []) if t.get("id")]

    posts, token = [], None
    while len(posts) < max_posts:
        params = {
            "max_results": min(100, max(5, max_posts - len(posts))),
            "tweet.fields": "created_at,public_metrics,referenced_tweets",
        }
        if not include_replies:
            params["exclude"] = "replies"
        if token:
            params["pagination_token"] = token
        r = x_get(f"{X_API}/users/{user['id']}/tweets", headers, params, "게시물 조회")
        page = r.json()
        for t in page.get("data", []):
            rt = [x for x in (t.get("referenced_tweets") or []) if x.get("type") == "retweeted"]
            kind = "RT" if rt else "글"
            link_id = rt[0]["id"] if rt else t["id"]  # RT는 원문으로 연결
            posts.append({"id": link_id, "date": t.get("created_at", "")[:10], "kind": kind, "text": t["text"]})
        token = page.get("meta", {}).get("next_token")
        if not token:
            break

    return {"user": user, "pinned": pinned, "posts": pinned_posts + posts[:max_posts]}


# ---------- Claude ----------
def ask_json(client: Anthropic, prompt: str, max_tokens: int):
    """JSON 응답 요청. 잘리거나 파싱 실패 시 한 번 더 시도."""
    last = None
    for _ in range(2):
        msg = client.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in msg.content if b.type == "text")
        try:
            return parse_json(text)
        except Exception as e:
            cut = " (응답이 길어서 잘림)" if msg.stop_reason == "max_tokens" else ""
            last = f"{e}{cut}"
    raise RuntimeError(f"Claude 응답을 해석하지 못했어요: {last}")


JSON_RULES = ("출력 규칙: 값 안에서는 큰따옴표(\")를 쓰지 말고 작은따옴표나 괄호를 써. "
              "evidence는 원문을 30자 이내로 줄여서. 줄바꿈 없이 한 줄로.")


def analyze_profile(client, data):
    u = data["user"]
    posts_txt = "\n".join(f"[#{n}][{p['date']}][{p['kind']}] {p['text']}"
                          for n, p in enumerate(data["posts"], 1))
    prompt = f"""다음은 X 계정 @{u['username']} ({u.get('name','')})의 공개 프로필과 최근 게시물이야.
선물 추천을 위해 이 사람의 취향을 분석해줘.

규칙:
- 게시물에 근거가 있는 것만 써. 추측은 confidence를 낮게.
- "갖고 싶다/사고 싶다/품절/위시/탐난다" 같은 표현은 wishlist에 우선 반영.
- 이미 샀거나 가진 물건은 owned에 넣어 (추천에서 제외할 용도).
- 건강·정치·종교 등 민감한 특성은 추론하지 마.
- RT는 본인 글보다 약한 신호로 취급.
- 각 게시물 앞의 [#번호]를 evidence_ids에 근거로 적어 (최대 3개, 실제 근거가 된 것만).

[소개] {u.get('description','')}
[위치] {u.get('location','')}

[게시물]
{posts_txt}

JSON만 출력 (interests·wishlist·owned는 각 최대 8개): {JSON_RULES}
{{
  "summary": "한두 문장 요약",
  "interests": [{{"name": "", "strength": "상/중/하", "evidence": "근거가 된 게시물 짧은 발췌", "evidence_ids": [12, 40]}}],
  "likes": ["좋아하는 브랜드·작품·캐릭터·음식 등"],
  "wishlist": [{{"item": "", "evidence": "", "evidence_ids": [3]}}],
  "owned": ["이미 가진 것"],
  "dislikes": ["싫어하는 것"],
  "style": "선호 스타일/미감 (근거 있을 때만)"
}}"""
    return ask_json(client, prompt, 8000)


def recommend(client, handle, profile, budget, relation, occasion, extra):
    prompt = f"""@{handle} 에게 줄 선물을 추천해줘. 한국에서 구매 가능한 것 위주로.

[취향 분석]
{json.dumps(profile, ensure_ascii=False, indent=1)}

[조건]
- 예산: {budget:,}원 이하 (가격대는 대략적으로)
- 관계: {relation}
- 상황: {occasion}
- 추가 요청: {extra or '없음'}

규칙:
- wishlist에 있는 것이 예산 안이면 최우선.
- owned에 있는 것과 dislikes는 제외.
- 뻔한 범용 선물(상품권, 텀블러 등)은 최대 1개.
- 관계에 비해 부담스럽거나 너무 사적인 선물은 피해.
- 8개 추천, 확신도 높은 순.
- evidence_ids에는 취향 분석에 있는 evidence_ids 중 이 선물의 근거가 되는 번호를 그대로 옮겨 (최대 3개).

JSON만 출력: {JSON_RULES}
{{"recommendations": [{{
  "name": "선물 이름",
  "price": "예상 가격대",
  "why": "왜 좋아할지 (취향과 연결)",
  "evidence": "근거 게시물 짧은 발췌",
  "evidence_ids": [12],
  "search_keyword": "쇼핑몰 검색용 키워드",
  "confidence": "상/중/하"
}}]}}"""
    return ask_json(client, prompt, 8000)["recommendations"]


# ---------- 디스크 저장소 (작업·캐시: 연결이 끊겨도 서버에 남음) ----------
BASE = os.path.join(tempfile.gettempdir(), "xgift")
os.makedirs(BASE, exist_ok=True)
CACHE_TTL = 60 * 60 * 24
JOB_STALE = 300  # 이 시간(초) 동안 갱신이 없으면 서버가 재시작된 것으로 본다


def _write(path: str, obj) -> None:
    tmp = f"{path}.{uuid.uuid4().hex}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def _read(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def cleanup_old(days: int = 3) -> None:
    now = time.time()
    for name in os.listdir(BASE):
        p = os.path.join(BASE, name)
        try:
            if now - os.path.getmtime(p) > days * 86400:
                os.remove(p)
        except OSError:
            pass


def cache_key(handle: str, max_posts: int, include_replies: bool) -> str:
    return hashlib.sha1(f"v2|{handle.lower()}|{max_posts}|{include_replies}".encode()).hexdigest()[:16]


def get_profile(client, handle, max_posts, include_replies, data, redo=False):
    """취향 분석 결과를 게시물 캐시와 같은 키로 저장. 게시물이 새로 수집된 뒤에는 다시 분석."""
    key = cache_key(handle, max_posts, include_replies)
    ppath = os.path.join(BASE, f"p_{key}.json")
    xpath = os.path.join(BASE, f"x_{key}.json")
    if not redo and os.path.exists(ppath) and os.path.exists(xpath):
        fresh = (time.time() - os.path.getmtime(ppath) < CACHE_TTL
                 and os.path.getmtime(ppath) >= os.path.getmtime(xpath))
        cached = _read(ppath) if fresh else None
        if cached:
            return cached, True
    profile = analyze_profile(client, data)
    _write(ppath, profile)
    return profile, False


def fetch_x(handle: str, max_posts: int, include_replies: bool, token: str):
    """24시간 디스크 캐시. 끊겼다 다시 실행해도 X 비용이 또 나가지 않는다."""
    key = cache_key(handle, max_posts, include_replies)
    path = os.path.join(BASE, f"x_{key}.json")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < CACHE_TTL:
        cached = _read(path)
        if cached:
            return cached
    data = fetch_x_raw(handle, max_posts, include_replies, token)
    _write(path, data)
    return data


def post_links(data) -> dict:
    """프롬프트의 게시물 번호(#n) → 트윗 URL."""
    name = data["user"]["username"]
    return {str(n): f"https://x.com/{name}/status/{p['id']}"
            for n, p in enumerate(data["posts"], 1) if p.get("id")}


def job_path(job_id: str) -> str:
    return os.path.join(BASE, f"job_{re.sub(r'[^a-f0-9]', '', job_id)}.json")


def job_update(job_id: str, **fields) -> None:
    job = _read(job_path(job_id)) or {}
    job.update(fields, ts=time.time())
    _write(job_path(job_id), job)


def run_job(job_id, handle, max_posts, include_replies, x_token, claude_key,
            budget, relation, occasion, extra, redo_profile=False):
    """백그라운드 스레드: 브라우저 연결과 무관하게 서버에서 끝까지 실행."""
    try:
        client = Anthropic(api_key=claude_key)
        job_update(job_id, step="📥 게시물 수집 중")
        data = fetch_x(handle, max_posts, include_replies, x_token)
        if not data["posts"]:
            raise RuntimeError("읽을 수 있는 게시물이 없어요.")
        job_update(job_id, step=f"🧠 취향 분석 중 (게시물 {len(data['posts'])}개)")
        profile, reused = get_profile(client, handle, max_posts, include_replies, data, redo_profile)
        if reused:
            job_update(job_id, step="🎁 저장된 취향 분석으로 선물 고르는 중")
        job_update(job_id, step="🎁 선물 고르는 중")
        recs = recommend(client, handle, profile, budget, relation, occasion, extra)
        job_update(job_id, status="done", step="완료",
                   result={"handle": handle, "profile": profile, "recs": recs, "n": len(data["posts"]),
                           "links": post_links(data)})
    except Exception as e:
        job_update(job_id, status="error", error=str(e))


def shop_links(kw: str) -> str:
    q = urllib.parse.quote(kw)
    return (f"[네이버쇼핑](https://search.shopping.naver.com/search/all?query={q}) · "
            f"[쿠팡](https://www.coupang.com/np/search?q={q})")


# ---------- 접근 제한 (secrets에 APP_PASSWORD가 있을 때만) ----------
app_pw = secret("APP_PASSWORD")
if app_pw and st.session_state.get("authed") is not True:
    st.title("🎁 X 선물 추천기")
    pw = st.text_input("비밀번호", type="password")
    if pw:
        if pw == app_pw:
            st.session_state.authed = True
            st.rerun()
        else:
            st.error("비밀번호가 달라요.")
    st.stop()


# ---------- UI ----------
st.title("🎁 X 선물 추천기")

with st.expander("🔑 API 키", expanded=not (secret("X_BEARER_TOKEN") and secret("ANTHROPIC_API_KEY"))):
    x_token = st.text_input("X Bearer Token", value=secret("X_BEARER_TOKEN"), type="password")
    claude_key = st.text_input("Anthropic API Key", value=secret("ANTHROPIC_API_KEY"), type="password")
    st.caption("입력한 키는 저장되지 않아요. 매번 입력하기 싫으면 Streamlit Secrets에 넣어두세요.")

handle = normalize_handle(st.text_input("X 계정", placeholder="@handle 또는 프로필 링크"))
x_token = clean_token(x_token)
claude_key = claude_key.strip()
if handle and not re.fullmatch(r"[A-Za-z0-9_]{1,15}", handle):
    st.warning("계정 아이디는 영문·숫자·밑줄 15자 이내예요. 표시 이름(닉네임)이 아니라 @ 뒤의 아이디를 넣어주세요.")
c1, c2 = st.columns(2)
budget = c1.number_input("예산(원)", min_value=5000, value=50000, step=10000)
relation = c2.selectbox("관계", ["친구", "연인", "가족", "직장 동료", "지인/팔로워"])
occasion = st.selectbox("상황", ["생일", "기념일", "크리스마스", "감사 선물", "집들이", "그냥"])
extra = st.text_input("추가 요청 (선택)", placeholder="예: 실용적인 걸로, 굿즈 말고")

with st.expander("⚙️ 수집 옵션"):
    max_posts = st.slider("읽을 게시물 수", 50, 500, 200, step=50)
    include_replies = st.checkbox("답글 포함", value=False)
    redo_profile = st.checkbox("취향 분석 다시 하기", value=False,
                               help="끄면 같은 계정·옵션의 24시간 이내 분석 결과를 재사용하고 선물 추천만 새로 해요.")
    if st.button("🔌 X 연결 테스트 (@XDevelopers 조회)"):
        try:
            r = x_get(f"{X_API}/users/by/username/XDevelopers",
                      {"Authorization": f"Bearer {x_token}"}, {}, "연결 테스트")
            st.success(f"연결 OK: {r.json().get('data', {}).get('name')} — 문제는 입력한 계정 쪽이에요.")
        except Exception as e:
            st.error(str(e))
    st.caption(f"예상 X API 비용: 약 ${max_posts * 0.005:.2f} (게시물 1개당 $0.005 기준, 같은 계정·옵션은 24시간 캐시)")

def evidence_md(item, links) -> str:
    """'근거: “발췌” · 원문 1 · 원문 2' 형식. 링크가 없으면 발췌만."""
    parts = []
    if item.get("evidence"):
        parts.append(f"근거: “{item['evidence']}”")
    urls = []
    for n in item.get("evidence_ids") or []:
        u = links.get(str(n).lstrip("#"))
        if u and u not in urls:
            urls.append(u)
    parts += [f"[원문 {k}]({u})" for k, u in enumerate(urls, 1)]
    return " · ".join(parts)


def _ev_urls(item, links):
    out = []
    for n in item.get("evidence_ids") or []:
        u = links.get(str(n).lstrip("#"))
        if u and u not in out:
            out.append(u)
    return out


def result_markdown(res, cond=None) -> str:
    p, links = res["profile"], res.get("links", {})
    L = [f"# @{res['handle']} 선물 추천", ""]
    if cond:
        L.append(f"- 조건: {cond.get('occasion','')} · {cond.get('relation','')} · "
                 f"예산 {int(cond.get('budget', 0)):,}원" + (f" · {cond['extra']}" if cond.get("extra") else ""))
    L.append(f"- 분석한 게시물: {res.get('n', '?')}개")
    L += ["", "## 취향 요약", p.get("summary", ""), ""]
    for title, key, name in (("관심사", "interests", "name"), ("위시 신호", "wishlist", "item")):
        if p.get(key):
            L.append(f"### {title}")
            for it in p[key]:
                extra = f" ({it['strength']})" if it.get("strength") else ""
                src = " ".join(f"[원문{k}]({u})" for k, u in enumerate(_ev_urls(it, links), 1))
                L.append(f"- **{it[name]}**{extra} — {it.get('evidence','')} {src}".rstrip())
            L.append("")
    L.append("## 추천 선물")
    for i, r in enumerate(res["recs"], 1):
        q = urllib.parse.quote(r.get("search_keyword") or r["name"])
        src = " ".join(f"[원문{k}]({u})" for k, u in enumerate(_ev_urls(r, links), 1))
        L += [f"### {i}. {r['name']} · {r.get('price','')} · 확신도 {r.get('confidence','')}",
              r.get("why", ""),
              f"- 근거: {r.get('evidence','')} {src}".rstrip(),
              f"- [네이버쇼핑](https://search.shopping.naver.com/search/all?query={q}) · "
              f"[쿠팡](https://www.coupang.com/np/search?q={q})", ""]
    return "\n".join(L)


def result_html(md: str, title: str) -> str:
    import html as H
    out = []
    for line in md.split("\n"):
        t = H.escape(line)
        t = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        if t.startswith("### "): out.append(f"<h3>{t[4:]}</h3>")
        elif t.startswith("## "): out.append(f"<h2>{t[3:]}</h2>")
        elif t.startswith("# "): out.append(f"<h1>{t[2:]}</h1>")
        elif t.startswith("- "): out.append(f"<li>{t[2:]}</li>")
        elif t: out.append(f"<p>{t}</p>")
    return (f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{H.escape(title)}</title>'
            '<style>body{font-family:system-ui,sans-serif;max-width:680px;margin:auto;padding:16px;line-height:1.6}'
            'h3{margin-bottom:4px}li{margin-left:1em}a{color:#1d9bf0}</style></head><body>'
            + "\n".join(out) + "</body></html>")


def render_result(res, cond=None, job_id=""):
    p = res["profile"]
    links = res.get("links", {})
    st.subheader(f"@{res['handle']} 취향 요약")
    st.write(p.get("summary", ""))
    if p.get("interests"):
        st.markdown("**관심사**")
        for it in p["interests"]:
            ev = evidence_md(it, links)
            st.markdown(f"- **{it['name']}** ({it.get('strength','')})" + (f"  \n  {ev}" if ev else ""))
    if p.get("wishlist"):
        st.markdown("**위시 신호**")
        for w in p["wishlist"]:
            ev = evidence_md(w, links)
            st.markdown(f"- **{w['item']}**" + (f"  \n  {ev}" if ev else ""))
    if not links:
        st.caption("이 결과는 원문 링크 기능 이전에 만든 것이라 링크가 없어요.")
    with st.expander("분석 상세 보기"):
        st.json(p)

    st.subheader("추천 선물")
    _render_recs(res, links)

    st.divider()
    md = result_markdown(res, cond)
    stamp = time.strftime("%Y%m%d")
    fname = f"선물추천_{res['handle']}_{stamp}"
    c1, c2 = st.columns(2)
    c1.download_button("💾 저장 (HTML)", result_html(md, fname), f"{fname}.html", "text/html",
                       use_container_width=True, help="휴대폰에서 열면 링크까지 눌리는 페이지로 보여요.")
    c2.download_button("📝 저장 (Markdown)", md, f"{fname}.md", "text/markdown",
                       use_container_width=True, help="메모 앱·노션·옵시디언에 붙여넣기 좋은 형식이에요.")


def _render_recs(res, links):
    for i, r in enumerate(res["recs"], 1):
        with st.container(border=True):
            st.markdown(f"**{i}. {r['name']}** · {r.get('price','')} · 확신도 {r.get('confidence','')}")
            st.write(r.get("why", ""))
            ev = evidence_md(r, links)
            if ev:
                st.markdown(ev)
            st.markdown(shop_links(r.get("search_keyword") or r["name"]))


@st.fragment(run_every=2)
def watch_job(job_id: str):
    job = _read(job_path(job_id)) or {}
    if job.get("status") != "running":
        st.rerun()
    if time.time() - job.get("ts", 0) > JOB_STALE:
        st.rerun()
    st.info(f"{job.get('step', '시작 중')}\n\n다른 앱에 다녀와도 서버에서 계속 진행돼요. 이 화면은 자동으로 갱신돼요.")


cleanup_old(days=7)


def recent_jobs(limit=15):
    jobs = []
    for name in os.listdir(BASE):
        if name.startswith("job_") and name.endswith(".json"):
            j = _read(os.path.join(BASE, name))
            if j and j.get("status") == "done":
                jobs.append((name[4:-5], j))
    jobs.sort(key=lambda x: x[1].get("ts", 0), reverse=True)
    return jobs[:limit]


with st.expander("📂 최근 결과 (서버 보관 7일)"):
    rj = recent_jobs()
    if not rj:
        st.caption("아직 저장된 결과가 없어요.")
    for jid, j in rj:
        c = j.get("cond") or {}
        label = (f"@{j.get('handle','?')} · {time.strftime('%m/%d %H:%M', time.gmtime(j.get('ts', 0) + 9 * 3600))}"
                 + (f" · {c.get('occasion','')}/{c.get('relation','')}/{int(c.get('budget', 0)) // 10000}만원" if c else "")
                 + (f" · {c['extra'][:15]}" if c.get("extra") else ""))
        if st.button(label, key=f"open_{jid}", use_container_width=True):
            st.query_params["job"] = jid
            st.rerun()
    st.caption("서버가 재시작되면 사라질 수 있어요. 오래 보관할 결과는 아래 저장 버튼으로 내려받으세요.")

if st.button("분석하고 추천받기", type="primary", use_container_width=True):
    if not (x_token and claude_key and handle):
        st.warning("키 두 개와 계정을 모두 입력해 주세요.")
        st.stop()
    new_id = uuid.uuid4().hex
    job_update(new_id, status="running", step="시작 중", handle=handle, created=time.time(),
               cond={"budget": budget, "relation": relation, "occasion": occasion, "extra": extra})
    threading.Thread(
        target=run_job, daemon=True,
        args=(new_id, handle, max_posts, include_replies, x_token, claude_key,
              budget, relation, occasion, extra, redo_profile),
    ).start()
    st.query_params["job"] = new_id  # 주소에 작업 번호를 남겨 두면 끊겼다 돌아와도 이어서 볼 수 있다
    st.rerun()

job_id = st.query_params.get("job")
if job_id:
    job = _read(job_path(job_id))
    if not job:
        st.warning("이 작업을 찾을 수 없어요 (서버가 재시작됐거나 3일이 지났어요). 다시 실행해 주세요.")
    elif job.get("status") == "running":
        if time.time() - job.get("ts", 0) > JOB_STALE:
            st.warning("작업이 중간에 멈춘 것 같아요 (서버 재시작 등). 같은 조건으로 다시 누르면 "
                       "수집한 게시물은 캐시에서 가져와서 X 비용이 또 들지 않아요.")
        else:
            watch_job(job_id)
    elif job.get("status") == "error":
        st.error(f"오류: {job.get('error')}")
    elif job.get("status") == "done":
        render_result(job["result"], job.get("cond"), job_id)
