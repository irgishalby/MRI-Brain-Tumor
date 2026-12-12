"""Page 4 - About: problem, dataset, limitations, credits, links."""
from html import escape

from nicegui import ui

from pages.layout import frame, heading, html, load_metrics


@ui.page("/about")
def about_page():
    a = load_metrics()["about"]
    with frame("/about"):
        with ui.element("section").classes("section"):
            heading("About this project", "Why it exists, and what it cannot do yet.", level=1)
            links = []
            for link in a["links"]:
                icon = f'<span class="material-icons" aria-hidden="true">{escape(link.get("icon", "link"))}</span>'
                if link.get("url"):
                    links.append(f'<a class="btn btn-ghost" href="{escape(link["url"])}" target="_blank" rel="noopener">'
                                 f'{icon}{escape(link["label"])}</a>')
                else:
                    links.append(f'<button class="btn btn-ghost" disabled>{icon}{escape(link["label"])} (coming soon)</button>')
            html(f'<div class="flex flex-wrap gap-3">{"".join(links)}</div>')

        for title, text in (("The problem", a["problem"]), ("Limitations", a["limitations"])):
            with ui.element("section").classes("section"):
                heading(title)
                body = (f"<ul>{''.join(f'<li>{escape(x)}</li>' for x in text)}</ul>" if isinstance(text, list)
                        else f"<p>{escape(text)}</p>")
                html(body).classes("prose")

        with ui.element("section").classes("section"):
            heading("Dataset")
            more = (f' <a href="{escape(a["dataset_url"])}" target="_blank" rel="noopener">View it on Kaggle</a>.'
                    if a.get("dataset_url") else "")
            html(f"<p>{escape(a['dataset'])}{more}</p>").classes("prose")

        with ui.element("section").classes("section"):
            heading("Credits")
            items = "".join(
                f'<li><a href="{escape(c["url"])}" target="_blank" rel="noopener">{escape(c["label"])}</a></li>' if c.get("url")
                else f"<li>{escape(c['label'])}</li>" for c in a["credits"])
            html(f"<ul>{items}</ul>").classes("prose")
