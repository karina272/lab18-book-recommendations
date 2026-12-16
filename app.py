"""Локальная веб-форма для лабораторной №18. Запуск: python app.py"""
from functools import lru_cache
import joblib
from flask import Flask, render_template, request
import books as lab

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16384

@lru_cache(maxsize=1)
def load_search():
    if not lab.MODEL_PATH.is_file():
        raise FileNotFoundError('Распакуйте архив целиком: не найден файл модели в папке artifacts.')
    # Загружайте только собственный файл модели, созданный лабораторной.
    bundle = joblib.load(lab.MODEL_PATH)
    books, _ = lab.load_catalog()
    return lab.prepare_search_catalog(books, bundle['model']), bundle['margin']

@app.route('/', methods=['GET', 'POST'])
def home():
    fields = dict(genre='*', hours='3', speed='150', top='5')
    rows, genres, error, limit = None, [], None, None
    try:
        catalog, margin = load_search()
        genres = sorted(catalog['genre'].dropna().unique())
        if request.method == 'POST':
            fields = {key: request.form.get(key, '').strip() for key in fields}
            if any(len(value) > 100 for value in fields.values()):
                raise ValueError('Слишком длинное значение поля.')
            query = lab.make_query(**fields)
            if query.genre != '*' and query.genre not in genres:
                raise ValueError('Выберите жанр из списка.')
            limit = lab.page_budget(query.hours, query.speed)
            selected = lab.select_books(catalog, query, margin)
            rows = selected.to_dict('records')
    except (ValueError, FileNotFoundError) as exc:
        error = str(exc)
    return render_template('index.html', genres=genres, fields=fields, rows=rows, limit=limit, error=error)

if __name__ == '__main__':
    from werkzeug.serving import make_server
    from threading import Timer
    import webbrowser
    server = make_server('127.0.0.1', 0, app)
    address = f'http://127.0.0.1:{server.server_port}'
    print(address, flush=True)
    Timer(1, lambda: webbrowser.open(address)).start()
    server.serve_forever()
