"""Verify manuscript references against Crossref REST API (api.crossref.org).
Queries each by bibliographic string, checks author-surname overlap to reject wrong-paper hits,
prints canonical DOI/year/volume/issue/pages and flags mismatches vs stated values."""
import json, urllib.parse, urllib.request, time, sys

# (key, stated_authors_surnames, title, stated_year, stated_vol, stated_pages)
REFS = [
 ("MSTF1994", ["Multi-Society"], "Medical aspects of the persistent vegetative state", "1994","330","1499-1508"),
 ("Giacino2002", ["Giacino"], "The minimally conscious state definition and diagnostic criteria","2002","58","349-353"),
 ("Laureys2010", ["Laureys"], "Unresponsive wakefulness syndrome a new name for the vegetative state or apallic syndrome","2010","8","68"),
 ("Teasdale1974", ["Teasdale","Jennett"], "Assessment of coma and impaired consciousness a practical scale","1974","2","81-84"),
 ("Giacino2018", ["Giacino","Katz"], "Practice guideline update recommendations summary disorders of consciousness","2018","91","450-460"),
 ("Schnakers2009", ["Schnakers"], "Diagnostic accuracy of the vegetative and minimally conscious state clinical consensus versus standardized neurobehavioral assessment","2009","9","35"),
 ("Wannez2017", ["Wannez"], "The repetition of behavioral assessments in diagnosis of disorders of consciousness","2017","81","883-889"),
 ("Devlin2018", ["Devlin"], "Clinical practice guidelines for the prevention and management of pain agitation sedation delirium immobility and sleep disruption in adult patients in the ICU","2018","46","e825-e873"),
 ("Sessler2002", ["Sessler"], "The Richmond Agitation-Sedation Scale validity and reliability in adult intensive care unit patients","2002","166","1338-1344"),
 ("Whyte2013", ["Whyte","Nakase-Richardson"], "Functional outcomes in traumatic disorders of consciousness 5-year outcomes traumatic brain injury model systems","2013","94","1855-1860"),
 ("Kowalski2021", ["Kowalski"], "Recovery of consciousness and functional outcome in moderate and severe traumatic brain injury","2021","78","548-557"),
 ("Johnson2023", ["Johnson","Bulgarelli"], "MIMIC-IV a freely accessible electronic health record dataset","2023","10","1"),
 ("vonElm2007", ["von Elm","Altman"], "The Strengthening the Reporting of Observational Studies in Epidemiology STROBE statement","2007","147","573-577"),
 ("Benchimol2015", ["Benchimol"], "The REporting of studies Conducted using Observational Routinely-collected health Data RECORD statement","2015","12","e1001885"),
 ("Collins2015", ["Collins","Reitsma"], "Transparent reporting of a multivariable prediction model for individual prognosis or diagnosis TRIPOD","2015","162","55-63"),
 ("Kondziella2020", ["Kondziella"], "European Academy of Neurology guideline on the diagnosis of coma and other disorders of consciousness","2020","27","741-756"),
 ("Provencio2020", ["Provencio","Hemphill"], "The Curing Coma Campaign framing initial scientific challenges","2020","33","1-12"),
 ("Edlow2021", ["Edlow","Claassen"], "Recovery from disorders of consciousness mechanisms prognosis and emerging therapies","2021","17","135-156"),
 ("Claassen2019", ["Claassen","Doyle"], "Detection of brain activation in unresponsive patients with acute brain injury","2019","380","2497-2505"),
 ("Austin2016", ["Austin","Lee","Fine"], "Introduction to the analysis of survival data in the presence of competing risks","2016","133","601-609"),
]

def query(title, authors):
    q="https://api.crossref.org/works?rows=1&query.bibliographic="+urllib.parse.quote(title+" "+" ".join(authors))
    req=urllib.request.Request(q, headers={"User-Agent":"refcheck/1.0 (mailto:alon3233@gmail.com)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        d=json.load(r)
    items=d.get("message",{}).get("items",[])
    return items[0] if items else None

def get(it,*ks):
    for k in ks:
        v=it.get(k)
        if v: return v
    return None

print(f"{'KEY':14} {'OK':3} {'DOI':32} yr/vol/pages  notes")
out={}
for key,auth,title,yr,vol,pg in REFS:
    try:
        it=query(title,auth)
    except Exception as e:
        print(f"{key:14} ERR query {e}"); continue
    if not it:
        print(f"{key:14} NO  -- NO CROSSREF MATCH"); continue
    cauth=[a.get("family","") for a in it.get("author",[])] if it.get("author") else []
    surn_ok = any(any(s.split()[-1].lower() in (c.lower()) or c.lower() in s.lower() for c in cauth) for s in auth) if cauth else False
    cyr=str((it.get("issued",{}).get("date-parts",[[None]])[0][0]))
    cvol=get(it,"volume"); cpg=get(it,"page"); doi=it.get("DOI","")
    cont=(it.get("container-title") or [""])[0]
    yr_ok = cyr==yr
    flags=[]
    if not surn_ok: flags.append("AUTHOR-MISMATCH")
    if not yr_ok: flags.append(f"year {cyr}!={yr}")
    if cvol and cvol!=vol: flags.append(f"vol {cvol}!={vol}")
    if cpg and pg.split('-')[0] not in (cpg or '') and cpg.split('-')[0]!=pg.split('-')[0]: flags.append(f"pg {cpg}!={pg}")
    ok = surn_ok and yr_ok and not any('vol' in f for f in flags)
    print(f"{key:14} {'YES' if ok else 'CHK':3} {doi:32} {cyr}/{cvol}/{cpg}  {cont[:30]} {'|'.join(flags)}")
    out[key]={"doi":doi,"year":cyr,"volume":cvol,"pages":cpg,"container":cont,"author_ok":surn_ok,"flags":flags}
    time.sleep(0.4)
json.dump(out,open("output/refs_verified.json","w"),indent=2)
print("\nwrote output/refs_verified.json")
