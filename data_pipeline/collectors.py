"""
Data collectors: PDF discovery & parsing, university page scraping.
"""
import os
import json
import re
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
from .config import DOCUMENTS_JSONL, DOC_ID_START_PDF, HTTP_HEADERS, HTTP_TIMEOUT
from .utils import download_pdf, is_pdf_url, is_research_paper_url
from .extractors import parse_pdf_to_text, build_chunks


# ═══════════════════════════════════════════════════════════════
# PDF collection
# ═══════════════════════════════════════════════════════════════

def collect_pdf_chunks() -> list[dict]:
    """Scan documents.jsonl, download & parse all relevant PDFs, return chunks."""
    pdf_urls: dict[str, str] = {}
    with open(DOCUMENTS_JSONL, encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            url = doc.get("url", "")
            if not is_pdf_url(url) or is_research_paper_url(url):
                continue
            if url not in pdf_urls:
                pdf_urls[url] = doc.get("title", "") or os.path.basename(url)

    print(f"  Discovered {len(pdf_urls)} relevant PDFs")
    chunks = []
    doc_id = DOC_ID_START_PDF

    for url, title in tqdm(pdf_urls.items(), desc="  PDFs"):
        fpath = download_pdf(url)
        if not fpath:
            continue
        try:
            text = parse_pdf_to_text(fpath, title, url)
            if len(text.strip()) >= 50:
                chunks.extend(build_chunks(text, doc_id, title, url, "program_requirements_pdf"))
                doc_id += 1
        except Exception:
            pass

    print(f"  → {len(chunks)} chunks from {doc_id - DOC_ID_START_PDF} PDFs")
    return chunks


# ═══════════════════════════════════════════════════════════════
# University facts (targeted extraction)
# ═══════════════════════════════════════════════════════════════

_NONSENSE = {  # known nav-menu entries to skip
    "首页", "新闻", "学校概况", "活动", "公告", "科研进展",
    "学校简介", "校务委员会", "校领导", "机构设置", "大事记", "影像报刊",
    "院所设置", "师资队伍", "书院生活", "教学培养", "科学研究",
    "学术期刊", "通知公告", "科研基地", "仪器平台", "规章制度",
    "成果转化", "国际合作", "党群园地", "招聘", "招生", "就业", "招标",
    "邮件", "Egate", "校历", "图书馆", "信息公开", "IT服务", "联系我们",
    "人才招聘", "资料下载", "新闻信息", "招生工作",
    "学院概况", "学院介绍", "院长寄语", "顾问委员会", "院务委员会",
    "研究中心", "联合实验室", "省部级研究中心", "采购公告", "EHS",
    "最新动向", "常用资料", "科研设备", "常任教授", "特聘教授",
    "研究人员", "支撑人员", "行政人员", "学生培养",
    "本科生培养", "研究生培养", "毕业答辩流程", "培养方案",
    "培养与学位授予相关细则", "远程答辩公示", "本硕博课程体系",
    "本科生教学教务", "研究生教学教务", "技能培训", "学生风采",
    "本科生招生", "研究生招生介绍一览", "硕士研究生招生",
    "博士研究生招生", "暑期项目", "实习就业", "宣讲会", "企业导师",
    "国际会议", "Newsletter", "国际交流", "年报", "卓越讲座",
    "青年论坛", "En", "中文", "English", "更多>>", "更多+",
    "阅读更多", "图书馆服务", "信息化服务", "访问",
    "附属学校", "附属幼儿园", "官方微信",
    "视觉与数据智能", "智能网络", "后摩尔芯片", "智慧电气",
    "机器人", "系统安全", "智能医学",
}


def extract_university_facts(doc_id_start: int = 5000) -> list[dict]:
    """Targeted extraction from ShanghaiTech main site → clean fact chunks."""
    all_chunks = []
    doc_id = doc_id_start

    # --- Homepage: college list + statistics ---
    try:
        r = requests.get("https://www.shanghaitech.edu.cn/",
                         timeout=HTTP_TIMEOUT, headers=HTTP_HEADERS)
        soup = BeautifulSoup(r.content, "html.parser")

        colleges = _find_colleges(soup)
        if colleges:
            text = "上海科技大学院系设置：\n" + "\n".join(colleges)
            all_chunks.extend(build_chunks(text, doc_id, "上海科技大学-院系设置",
                                           "https://www.shanghaitech.edu.cn/", "university"))
            doc_id += 1

        stats = _find_stats(soup)
        if stats:
            all_chunks.extend(build_chunks(stats, doc_id, "上海科技大学-关键统计数据",
                                           "https://www.shanghaitech.edu.cn/", "university"))
            doc_id += 1
    except Exception as e:
        print(f"  [university] homepage: {e}")

    # --- jgsz: department descriptions ---
    try:
        r = requests.get("https://www.shanghaitech.edu.cn/jgsz/list.htm",
                         timeout=HTTP_TIMEOUT, headers=HTTP_HEADERS)
        soup = BeautifulSoup(r.content, "html.parser")
        depts = _find_departments(soup)
        if depts:
            all_chunks.extend(build_chunks(depts, doc_id, "上海科技大学-组织架构",
                                           "https://www.shanghaitech.edu.cn/jgsz/list.htm",
                                           "university"))
            doc_id += 1
    except Exception as e:
        print(f"  [university] jgsz: {e}")

    # --- zs: admission ---
    try:
        r = requests.get("https://www.shanghaitech.edu.cn/zs/list.htm",
                         timeout=HTTP_TIMEOUT, headers=HTTP_HEADERS)
        soup = BeautifulSoup(r.content, "html.parser")
        zs = _find_admission(soup)
        if zs:
            all_chunks.extend(build_chunks(zs, doc_id, "上海科技大学-招生信息",
                                           "https://www.shanghaitech.edu.cn/zs/list.htm",
                                           "university"))
            doc_id += 1
    except Exception as e:
        print(f"  [university] zs: {e}")

    # --- Sister colleges ---
    for name, url in [
        ("物质科学与技术学院", "https://spst.shanghaitech.edu.cn/"),
        ("生命科学与技术学院", "https://slst.shanghaitech.edu.cn/"),
        ("创业与管理学院", "https://sem.shanghaitech.edu.cn/"),
        ("创意与艺术学院", "https://sca.shanghaitech.edu.cn/"),
        ("生物医学工程学院", "https://bme.shanghaitech.edu.cn/"),
    ]:
        try:
            r = requests.get(url, timeout=HTTP_TIMEOUT, headers=HTTP_HEADERS)
            soup = BeautifulSoup(r.content, "html.parser")
            for tag in soup(["script", "style", "nav", "header", "footer"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            text = re.sub(r"\n{3,}", "\n\n", text)
            if text and len(text) > 50:
                all_chunks.extend(build_chunks(
                    f"文档标题: {name}\n来源: {url}\n\n{text}",
                    doc_id, name, url, "university"))
                doc_id += 1
        except Exception:
            pass

    return all_chunks


# --- internal helpers ---

def _find_colleges(soup: BeautifulSoup) -> list[str]:
    names = []
    pat = re.compile(
        r"^(?:[\u4e00-\u9fff]+(?:学院|研究所|中心|研究院|教研部)|"
        r"SHINE项目|\d+研究院|iHuman研究所)$"
    )
    for tag in soup.find_all(["a", "span", "div", "li"]):
        t = tag.get_text(strip=True)
        if pat.match(t) and t not in names:
            names.append(t)
    return names


def _find_stats(soup: BeautifulSoup) -> str:
    body = soup.get_text(separator=" ", strip=True)
    m = re.search(r"数据截止于\d{4}年\d{1,2}月.*?(?:首页|Copyright|$)", body)
    if not m:
        m = re.search(r"(\d+院所设置\d+教职工\d+本科招生专业.*?科研论文)", body)
        return f"上海科技大学关键统计数据：\n{m.group(1)}" if m else ""
    raw = m.group().replace("首页", "").replace("Copyright", "").strip()
    raw = re.sub(r"\s+", " ", raw)
    raw = raw.replace("走进上科大立志  成才  报国  裕民", "")
    for old, new in [
        ("院所设置", "个院所"), ("教职工", "名教职工"),
        ("本科招生专业", "个本科招生专业"), ("本科招生省市", "个本科招生省市"),
        ("本科生", "名本科生"), ("博士点", "个博士点"), ("硕士点", "个硕士点"),
        ("教授", "名教授"), ("硕士研究生", "名硕士研究生"),
        ("博士研究生", "名博士研究生"), ("科研论文", "篇科研论文"),
    ]:
        raw = raw.replace(old, new)
    return f"上海科技大学关键统计数据：\n{raw.strip()}"


def _find_departments(soup: BeautifulSoup) -> str:
    lines = []
    cur_name, cur_desc = None, []
    dept_pat = re.compile(r"^[\u4e00-\u9fff（）()]+(?:处|办公室|中心|院|部|委|会)$")
    college_pat = re.compile(
        r"^(?:[\u4e00-\u9fff]+(?:学院|研究所|中心|研究院|教研部)|SHINE项目|\d+研究院|iHuman研究所)$"
    )
    for tag in soup.find_all(["h3", "h4", "h5", "p", "div", "a", "strong", "b"]):
        t = tag.get_text(strip=True)
        if not t:
            continue
        if dept_pat.match(t) and not college_pat.match(t) and 4 <= len(t) <= 30:
            if cur_name:
                lines.append(f"{cur_name}：{' '.join(cur_desc)}" if cur_desc else cur_name)
            cur_name, cur_desc = t, []
        elif cur_name and len(t) > 15:
            cur_desc.append(t)
    if cur_name:
        lines.append(f"{cur_name}：{' '.join(cur_desc)}" if cur_desc else cur_name)
    return "上海科技大学组织架构与职能部门：\n\n" + "\n\n".join(lines) if lines else ""


def _find_admission(soup: BeautifulSoup) -> str:
    paras = []
    for tag in soup.find_all(["p", "div", "span"]):
        t = tag.get_text(strip=True)
        if not t or len(t) < 30:
            continue
        if any(w == t for w in _NONSENSE):
            continue
        meaningful = [l for l in t.split("\n") if l.strip() not in _NONSENSE
                      and len(l.strip()) > 2]
        if meaningful:
            paras.append("\n".join(meaningful))
    return "上海科技大学招生信息：\n" + "\n\n".join(paras[:10]) if paras else ""
