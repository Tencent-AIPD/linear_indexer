"""Read-only RULER resource inventory on the actual evaluation host."""
import importlib.util
import os
from pathlib import Path

from lb2_data import hub_roots


def main():
    print(f'HF_HOME: {os.getenv("HF_HOME", "(default)")}')
    for package in ('datasets', 'nltk', 'wonderwords', 'requests', 'pyarrow'):
        print(f'Package {package}: {"installed" if importlib.util.find_spec(package) else "MISSING"}')
    found = False
    for root in hub_roots():
        snapshots = root/'datasets--baber--paul_graham_essays/snapshots'
        for p in sorted(snapshots.glob('*/essays.parquet')):
            print(f'Paul Graham raw material: {p} ({"readable" if p.is_file() else "BROKEN LINK"})')
            found |= p.is_file()
        processed = root.parent/'datasets/baber___paul_graham_essays'
        for p in sorted(processed.glob('*/*/*/*.arrow')):
            print(f'Paul Graham datasets cache: {p}')
    if not found:
        print('Paul Graham raw snapshot not found in the checked roots.')
    try:
        import nltk
        location = nltk.data.find('tokenizers/punkt_tab/english/')
        needed = ('collocations.tab', 'sent_starters.txt', 'abbrev_types.txt', 'ortho_context.tab')
        for name in needed:
            with location.join(name).open() as stream:
                stream.read(1)
        print(f'NLTK English punkt_tab: OK ({location})')
    except (ImportError, LookupError, OSError) as error:
        print(f'NLTK English punkt_tab: MISSING/UNREADABLE ({type(error).__name__})')
    print('RULER tasks are generated for the target tokenizer and lengths, not loaded as one dataset.')
    print('QA SQuAD/Hotpot: harness qa_utils.download_json uses HTTP and only an in-memory cache.')
    print('Copied Hugging Face caches alone do not make those two QA tasks offline-ready.')
    print('No downloads or task generation were performed by this check.')


if __name__ == '__main__':
    main()
