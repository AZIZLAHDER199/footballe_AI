"""Shared NiceGUI components of the French desktop studio."""
from __future__ import annotations

from nicegui import ui

from app.report import fmt, kit


def tag(element, key):
    return element.props("data-testid="+key) if key else element


def box(classes="", key=""):
    return tag(ui.element("div").classes(classes),key)


def text(value="", classes="", key=""):
    return tag(ui.label(str(value)).classes(classes),key)


def note(value, key=""):
    return text(value,"note",key)


def button(title, handler, icon=None, key="", style="", hint=None):
    btn = ui.button(title,icon=icon,on_click=handler,color=None).props("flat dense no-caps")
    btn.classes("action "+style)
    if hint or not title:
        label = hint or key
        btn.props["aria-label"]=label
        btn.tooltip(label)
    return tag(btn,key)


def select(options, value, on_change=None, key="", label=None, css=""):
    element=ui.select(options,label=label,value=value,on_change=on_change)
    return tag(element.props("dense outlined options-dense behavior=menu").classes("choice "+css),key)


def field(label, value="", key="", **kwargs):
    return tag(ui.input(label,value=value,**kwargs).props("dense outlined").classes("fill"),key)


def number(label, value, key, low=0., high=None):
    return tag(ui.number(label,value=value,min=low,max=high,precision=2)
               .props("dense outlined").classes("fill"),key)


def progress(key):
    return tag(ui.linear_progress(0,show_value=False).props("rounded size=6px"),key)


def indicator(label, key="", hint=None):
    with box("metric"):
        text(label,"small")
        value=text("—","figure",key)
        if hint:
            value.tooltip(hint)
        return value


def pair(title, value, key=""):
    with box("line"):
        text(title,"muted")
        return text(value,"strong",key)


def section(title, icon=None):
    with box("rowline"):
        if icon:
            ui.icon(icon,size="18px").classes("mint")
        text(title,"heading")


def teams(roster):
    with box("rowline justify-center"):
        for k,field_name in enumerate(("home","away"),1):
            with box("rowline"):
                ui.icon("circle",size="9px").style("color:"+kit(roster,k))
                text(roster[field_name],"team-name")


SHAPE = [("players","À l’image",0,""),("block_height_m","Profondeur",1," m"),
         ("block_width_m","Largeur",1," m"),("compactness_m","Compacité",1," m"),
         ("occupied_area_m2","Surface",0," m²"),("centre","Centre (x, y)",0,"")]


class TeamShape:
    """Reuse the same cells on every clock tick instead of remounting the panel."""
    def __init__(self):
        self.cells={}
        for field_name,title,_,_ in SHAPE:
            with box("statline"):
                text(title,"muted")
                self.cells[field_name]=[text("—","number") for _ in range(2)]

    def update(self, shape):
        for field_name,_,digits,unit in SHAPE:
            for i,cell in enumerate(self.cells[field_name],1):
                values=shape.get(str(i),{})
                if field_name=="centre":
                    x,y=values.get("centroid_x_m"),values.get("centroid_y_m")
                    value="—" if x is None or y is None else f"{x:.0f} · {y:.0f}"
                else:
                    value=fmt(values.get(field_name),digits,unit)
                cell.set_text(value)


def info(message, error=False):
    ui.notify(str(message),color="negative" if error else "dark",text_color="white",
              icon="info_outline" if error else "check_circle_outline",
              position="bottom",timeout=4800 if error else 2400,close_button=True)


def reason(exc):
    return str(getattr(exc,"detail",None) or str(exc) or "Action impossible.")[:220]
