"""Collect distinct priced PakWheels advertisements and capture the collection window."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.request import urlopen, Request
from urllib.parse import urljoin
from lxml import html
from PyQt5.QtWidgets import QApplication, QTextBrowser

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path)
parser.add_argument('--start', type=int, default=1)
parser.add_argument('--step', type=int, default=1)
parser.add_argument('--target', type=int, default=515)
args = parser.parse_args()
args.output.mkdir(exist_ok=False, parents=True)
app = QApplication([])
window = QTextBrowser()
window.setWindowTitle('PakWheels collection monitor')
window.resize(1080, 660)
window.setStyleSheet('background:white;color:#162b43;padding:18px;font:16px monospace')
window.show()
def status(title, lines, image=None):
    window.setPlainText(title+'\n'+'='*64+'\n\n'+'\n'.join(map(str,lines)))
    app.processEvents()
    if image:
        if not window.grab().save(str(args.output/image)):
            raise IOError('Cannot capture collection window')
    print(title,lines[:2],flush=True)

records = {}
log = []
page = args.start
while len(records)<args.target and len(log)<55:
    url=f'https://www.pakwheels.com/used-cars/search/-/?page={page}'
    for retry in range(3):
        try:
            with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=25) as response:
                raw=response.read()
            break
        except OSError:
            if retry==2:raise
            time.sleep(2)
    stamp=datetime.now(timezone.utc).isoformat()
    cards=html.fromstring(raw).xpath('//li[contains(@class,"classified-listing")]')
    if not cards:raise ValueError('No listing cards in '+url)
    old=len(records)
    new=[]
    for card in cards:
        try:
            button=card.xpath('.//button[@data-price][@data-ga4-event]')[0]
            event=json.loads(button.get('data-ga4-event'))
            info=[' '.join(el.text_content().split()) for el in card.xpath('.//ul[contains(@class,"search-vehicle-info-2")]/li')]
            ad=button.get('data-ad-id')
            href=card.xpath('string(.//a[contains(@class,"car-name")]/@href)')
            row=dict(listing_id=ad,manufacturer=event['item_category2'],model=event['item_category3'],year=int(info[0]),mileage=int(re.sub(r'\D','',info[1])),engine_cc=int(re.sub(r'\D','',info[3])),fuel=info[2],transmission=info[4],price=float(button.get('data-price')),url=urljoin(url,href),source_page=url,collected_at_utc=stamp)
            if not ad or not href or ad in records or row['price']<=0 or row['engine_cc']<=0 or not 1950<=row['year']<=2026:continue
        except (ValueError,IndexError,KeyError,TypeError):continue
        records[ad]=row
        new.append(f"{ad:12} {row['manufacturer']:12} {row['model']:16} {row['price']:>12,.0f}")
    log.append(dict(page=page,url=url,new_unique_cars=len(new),total_unique_cars=len(records),cards=len(cards),sha256=hashlib.sha256(raw).hexdigest(),retrieved_utc=stamp))
    status('READ AND PARSE LISTING CARDS',[url,stamp,'',f'Page {page}: {len(cards)} cards | {len(new)} new priced listings',f'Cumulative unique listing IDs: {len(records)}','','Listing ID   Manufacturer Model               Price (PKR)',*new[:10]],'01_parse.png' if len(log)==1 else ('02_deduplicate.png' if old<250<=len(records) else None))
    page+=args.step
    if len(records)<args.target:time.sleep(.6)
csvpath=args.output/'listings.csv'
with csvpath.open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=next(iter(records.values())).keys());w.writeheader();w.writerows(records.values())
(args.output/'collection_log.json').write_text(json.dumps(log,indent=2))
with csvpath.open(encoding='utf8') as f: exported=list(csv.DictReader(f))
status('EXPORT AND VERIFY CSV',[csvpath.name,f'{len(log)} source pages read',f'{len(exported)} data rows',f'{len(set(r["listing_id"] for r in exported))} distinct listing IDs',f'{len(set(r["url"] for r in exported))} distinct listing URLs','','First page: '+log[0]['url'],'Last page:  '+log[-1]['url'],'','CSV SHA-256:',hashlib.sha256(csvpath.read_bytes()).hexdigest(),'',datetime.now(timezone.utc).isoformat()],'03_export.png')
