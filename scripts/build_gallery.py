"""Create a portable offline HTML index beside the actual PNG/PDF figures."""
import argparse
import html
import json
from pathlib import Path, PureWindowsPath


def basename(path):
    return PureWindowsPath(path).name if '\\' in path else Path(path).name


def build(folder):
    folder=Path(folder)
    manifest=json.loads((folder/'figure_manifest.json').read_text(encoding='utf-8'))
    cards=[]
    for item in manifest['figures']:
        title=html.escape(f"{item['id']} · {item['title']}")
        question=html.escape(item['question'])
        if item['status']=='generated':
            png=next(basename(p) for p in item['outputs'] if p.endswith('.png'))
            pdf=next(basename(p) for p in item['outputs'] if p.endswith('.pdf'))
            assert (folder/png).exists() and (folder/pdf).exists()
            media=f'<a href="{html.escape(png)}"><img loading="lazy" src="{html.escape(png)}" alt="{title}"></a>'
            links=f'<a href="{html.escape(png)}">PNG 原图</a> · <a href="{html.escape(pdf)}">矢量 PDF</a>'
        else:
            media='<p class="missing">'+html.escape(item.get('reason','No evidence'))+'</p>'
            links='缺少证据，未生成实验图'
        notes=''.join('<li>'+html.escape(note)+'</li>' for note in item.get('notes',[]))
        cards.append(f'<article data-text="{title.lower()} {question.lower()}"><h2>{title}</h2><p>{question}</p>{media}<p>{links}</p><details><summary>证据与解读边界</summary><ul>{notes}</ul><p>原始数据来源及 SHA256 见 figure_manifest.json。</p></details></article>')
    counts=manifest['counts']
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ReMemTree · 实验证据图册</title>
<style>body{font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;background:#f4f7fa;color:#183047;margin:0}header,main{max-width:1440px;margin:auto;padding:32px}header{padding-bottom:12px}h1{font-size:32px;margin:0}h2{font-size:18px;line-height:1.4}header p{max-width:1000px}input{box-sizing:border-box;width:100%;padding:14px;border:1px solid #bac9d6;border-radius:8px;font:inherit}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:22px}article{background:white;padding:22px;border-radius:12px;box-shadow:0 2px 8px #19395312}img{width:100%;height:auto}a{color:#006b83}details{font-size:13px;color:#516779}.missing{padding:45px 10px;background:#f4eee2;color:#72572a}small{color:#516779}@media(max-width:500px){main{grid-template-columns:1fr;padding:14px}header{padding:20px}}</style>
<header><h1>ReMemTree · 实验证据图册</h1><p>''' + f"{counts['generated']} 种已生成图示 · {counts['skipped']} 项缺少证据 · {counts['error']} 项绘图错误" + '''</p><p>图表来自保存的真实预测、训练日志、执行账本和数值诊断。它们帮助检查模型行为，不能替代数学证明。点击图片查看原图；PDF 可用于论文排版。</p><p>持久预测说明：persistence_raw 与 FullBasis/persistence_raw 是同一个未裁剪最后值规则的不同 checkpoint 来源标签，不是两个独立方法。固定规则的种子标签不代表独立重新训练；排名按图中保留的执行标签计算，不将重复标签当成额外独立证据。</p><input id="filter" placeholder="按编号、英文标题或问题检索，例如 F37、memory、prediction"><p><a href="figure_manifest.json">完整证据清单</a> · <a href="INDEX.md">图示目录</a></p></header><main>''' + '\n'.join(cards)+'''</main><script>document.getElementById('filter').addEventListener('input',e=>{const q=e.target.value.toLowerCase().trim();document.querySelectorAll('article').forEach(x=>x.hidden=!x.dataset.text.includes(q));});</script></html>'''
    (folder/'gallery.html').write_text(page,encoding='utf-8')
    print(folder/'gallery.html')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--figures',default='figures');a=p.parse_args();build(a.figures)
