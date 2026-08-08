#!/usr/bin/env python3
"""Parse arxiv API response from stdin or fetch a list of IDs/queries."""
import sys, subprocess, xml.etree.ElementTree as ET

NS = {'a': 'http://www.w3.org/2005/Atom'}


def fetch(url):
    r = subprocess.run(['curl', '-s', '--max-time', '60', url],
                       capture_output=True, text=True, timeout=70)
    return r.stdout


def parse_entries(xml_text):
    out = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        print(f"PARSE ERROR: {e}", file=sys.stderr)
        print(xml_text[:500], file=sys.stderr)
        return out
    for e in root.findall('a:entry', NS):
        try:
            title = e.find('a:title', NS).text.strip().replace('\n', ' ') if e.find('a:title', NS) is not None else ''
        except Exception:
            title = ''
        try:
            aid = e.find('a:id', NS).text.strip().split('/abs/')[-1] if e.find('a:id', NS) is not None else '?'
        except Exception:
            aid = '?'
        try:
            pub = e.find('a:published', NS).text[:10]
        except Exception:
            pub = ''
        try:
            authors = ', '.join(a.find('a:name', NS).text for a in e.findall('a:author', NS))
        except Exception:
            authors = ''
        try:
            summary = e.find('a:summary', NS).text.strip().replace('\n', ' ') if e.find('a:summary', NS) is not None else ''
        except Exception:
            summary = ''
        cats = ', '.join(c.get('term') for c in e.findall('a:category', NS))
        out.append({'id': aid, 'title': title, 'pub': pub, 'authors': authors,
                    'cats': cats, 'summary': summary})
    return out


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--fetch':
        url = sys.argv[2]
        xml_text = fetch(url)
    else:
        xml_text = sys.stdin.read()
    entries = parse_entries(xml_text)
    for i, e in enumerate(entries, 1):
        print(f"{i}. [{e['id']}] {e['title']}")
        print(f"   {e['pub']} | {e['cats']}")
        print(f"   {e['authors'][:120]}")
        print(f"   ABS: {e['summary'][:400]}")
        print()


if __name__ == '__main__':
    main()
