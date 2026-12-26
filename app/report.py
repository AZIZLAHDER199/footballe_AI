"""Portable, self-contained French report. No remote assets, scripts or personal metadata."""
from html import escape
import re


def fmt(v,d=1,unit=""):
    return "—" if v is None else f"{v:.{d}f}".replace(".",",")+unit


def kit(roster,i):
    c=roster.get("color"+str(i))
    if c and re.fullmatch("#[0-9A-Fa-f]{6}",c):return c
    return ["#68beff","#ffa66a"][i-1]


def grid(data):
    peak=max(data,default=0)
    if not peak:return "<p>Pas de positions calibrées exploitables.</p>"
    squares=""
    for n,count in enumerate(data):
        power=(count/peak)**.5
        color=f"rgb({int(23+226*power)},{int(75+119*power)},{int(65-10*power)})"
        squares+=f'<rect x="{(n%12)*30}" y="{(n//12)*29}" width="30" height="29" fill="{color}"><title>{count} observations</title></rect>'
    return ('<svg viewBox="0 0 360 232" role="img" aria-label="Densité des positions">'+squares+
        '<g fill="none" stroke="#fff" stroke-opacity=".75"><rect x="2" y="2" width="356" height="228"/>'
        '<path d="M180 2V230M2 49H58V183H2M358 49H302V183H358"/><circle cx="180" cy="116" r="31"/></g></svg>')


def report(s,roster):
    names=[escape(roster[k]) for k in ("home","away")]
    title=" · ".join(names)
    maps=""
    for i,k in enumerate(("1","2")):
        zones=s.get("zones",{}).get(k,[])
        occupied=f"{sum(v>0 for v in zones)} / 12 zones" if any(zones) else "Zones indisponibles"
        maps+=f'<section><h3><b style="background:{kit(roster,i+1)}"></b>{names[i]}</h3>'+grid(s.get("heat",{}).get(k,[]))+f'<p>{occupied}</p></section>'
    rows=""
    for k,v in sorted(s["players"].items(),key=lambda pair:-pair[1]["seconds"]):
        person=roster["players"].get(k,{})
        label=escape(person.get("name",""))+" "+escape(person.get("number",""))
        if person.get("segment"):label+=f' (segment {int(person["segment"])})'
        distance=fmt(v['metres']) if v["valid_s"]>0 else "—"
        rows+=f"<tr><td>{int(k)}</td><td>{label}</td><td>{fmt(v['seconds'])}</td><td>{fmt(v['valid_s'])}</td><td>{distance}</td></tr>"
    shape=""
    for entry in s.get("timeline",[]):
        controls=entry.get("possession")
        for i,k in enumerate(("1","2")):
            team=entry["teams"].get(k,{})
            cells="".join("<td>"+fmt(team.get(field))+"</td>" for field in
                          ("players","block_height_m","block_width_m","compactness_m","occupied_area_m2"))
            percent=str(controls["team"+k])+" %" if controls else "—"
            start=entry["start_s"]
            shape+=f"<tr><td>{start}–{fmt(min(start+30,s['duration_s']),1)}</td><td>{names[i]}</td><td>{fmt(entry['calibrated_s'])}</td>{cells}<td>{percent}</td></tr>"
    possession=s.get("possession")
    control=(f"Possession approximative sur {fmt(possession['classified_s'])} s classées. {names[0]} {possession['team1']} %, {names[1]} {possession['team2']} %."
             if possession else "Possession masquée. Les observations ne permettent pas une attribution suffisamment fiable.")
    shots=", ".join(fmt(t,2," s") for t in s["shot_times"]) or "Aucun signal suffisamment fiable"
    return f"""<!doctype html><html lang="fr"><meta charset="utf-8"><title>Onze · {title}</title>
<style>
*{{box-sizing:border-box}}body{{font:15px system-ui;color:#192e32;max-width:1060px;margin:36px auto;padding:20px}}
header{{padding:28px;background:#10211f;color:white;border-radius:12px}}
h1{{font-size:34px;letter-spacing:-1px;margin:10px 0}}h2{{margin:32px 0 9px;font-size:21px}}
h3{{color:#16624a;font-size:17px}}small{{color:#d0fb65;font-weight:750;letter-spacing:1px}}b{{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:8px}}
p{{line-height:1.55}}.maps{{display:grid;grid-template-columns:1fr 1fr;gap:30px}}section{{break-inside:avoid}}
svg{{width:100%;border-radius:6px}}table{{border-collapse:collapse;width:100%;text-align:right;font-size:13px}}
td,th{{border-bottom:1px solid #d3dcdc;padding:8px 5px}}td:nth-child(2),th:nth-child(2){{text-align:left;overflow-wrap:anywhere}}
tr{{break-inside:avoid}}th{{background:#e7efed}}tr:nth-child(even){{background:#f6faf9}}
aside{{border-left:3px solid #eeaa53;background:#fff7ed;padding:13px 19px;line-height:1.5}}
footer{{color:#566e73;margin-top:24px;font-size:12px}}@media print{{body{{margin:0;padding:0;font-size:12px}}td,th{{font-size:10px}}header{{color:#183331;background:white;padding:0}}small{{color:#215145}}}}
</style><header><small>ONZE &nbsp; / &nbsp; RAPPORT DU STAFF</small><h1>{title}</h1>
{fmt(s['duration_s'])} s de vidéo &nbsp; · &nbsp; {fmt(s['active_s'])} s analysées &nbsp; · &nbsp; {int(s['number_of_tracks'])} pistes &nbsp; · &nbsp; {escape(str(s['model']))}</header>
<h2>Qualité du suivi</h2>
<p>Joueurs et gardiens par plan analysé en moyenne {fmt(s['players_per_main_frame']['average'])}. Ballon détecté sur {fmt(s['ball_percent_sampled_frames'])} % des échantillons.
Perte maximale {fmt(s['longest_loss'])} s. Calibration retenue sur {s['calibrated']} / {s['main']} images. Médiane de {fmt(s['median_track_length'])} détections par piste.
Changements d’équipe avant et après consolidation {s['raw_team_label_changes']} / {s['team_switches_after_majority_vote']}. Temps du traitement initial par minute de vidéo {fmt(s.get('source_processing_s'),1,' s')}.</p>
<aside>{control}<br>Tirs potentiels · {shots}. Les ralentis détectés sont exclus. Le temps analysé ne mesure pas le temps de jeu officiel. Aucun verdict arbitral.</aside>
<h2>Occupation du terrain</h2><div class="maps">{maps}</div>
<p>Positions calibrées cumulées. Les zones jaunes sont plus fréquentées. Chaque équipe utilise sa propre échelle. Les changements de côté ne sont pas inversés.</p>
<h2>Évolution des blocs</h2>
<p>Valeurs moyennes sur les seuls échantillons calibrés avec au moins quatre joueurs de champ visibles. La compacité désigne la distance moyenne au centre du bloc.</p>
<table><thead><tr><th>Temps (s)</th><th>Équipe</th><th>Cal. (s)</th><th>Joueurs</th><th>Prof. (m)</th><th>Larg. (m)</th><th>Comp. (m)</th><th>Surf. (m²)</th><th>Poss. approx.</th></tr></thead><tbody>{shape}</tbody></table>
<h2>Suivi individuel partiel</h2>
<p>Les mesures concernent la piste entière. Le nom saisi ne confirme que le segment indiqué. Une piste peut changer d’identité. Les distances partielles excluent les intervalles interrompus et les vitesses invraisemblables. La perspective TV et le mouvement de caméra peuvent fausser les résultats.</p>
<table><thead><tr><th>ID</th><th>Affectation manuelle</th><th>Présence (s)</th><th>Mesurable (s)</th><th>Distance estimée (m)</th></tr></thead><tbody>{rows}</tbody></table>
<footer>Base code by Abdullah Tarek, used with permission, adapted and extended by Abdelaziz Lahder.</footer></html>"""
