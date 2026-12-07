// Tableau « Derniers passages » : vignette, heure, type, sens, vitesse, plaque (à la demande).
const PCLS={car:'Voiture',motorcycle:'Moto',bus:'Bus',truck:'Camion'};
function passagesTable(rows, opts){
  opts=opts||{};
  if(!rows.length) return emptyBlock('Aucun passage pour l\u2019instant','Chaque véhicule qui franchit une ligne de comptage s\u2019inscrit ici avec son type, son sens, sa vitesse et sa plaque.','',true);
  return `<table class="passages"><thead><tr><th></th><th>Heure</th>${opts.cam?'<th>Caméra</th>':''}<th>Type</th><th>Sens</th><th class="num">Vitesse</th><th>Plaque</th></tr></thead><tbody>`+
   rows.map(p=>`<tr>
     <td>${p.thumb?`<img class="pthumb" src="${p.thumb}" loading="lazy" alt="">`:'<span class="pthumb" title="Pas de vignette"></span>'}</td>
     <td class="mono">${new Date(p.ts*1000).toLocaleTimeString('fr-FR')}</td>
     ${opts.cam?`<td class="mono small">${esc(p.camera_id)}</td>`:''}
     <td><span class="cls cls-${esc(p.cls)}">${esc(PCLS[p.cls]||p.cls)}</span></td>
     <td>${esc(p.direction)}</td>
     <td class="num mono">${p.speed_kmh==null?'<span class="muted" title="Caméra non calibrée">—</span>':Math.round(p.speed_kmh)+' km/h'}</td>
     <td id="pl-${p.id}">${p.has_plate?(opts.canPlate?`<button class="mini" onclick="showPlate('${p.id}')">🔒 Afficher</button>`:'<span class="muted">lue (accès restreint)</span>'):`<span class="muted small">${esc(p.plate)}</span>`}</td>
   </tr>`).join('')+'</tbody></table>';
}
async function showPlate(id){
  const r=await post(`/api/passages/${id}/plate`);
  document.getElementById('pl-'+id).innerHTML = r.ok ? `<span class="plate">${esc(r.plate)}</span>` : `<span class="sev-high small">${esc(r.error||'refusé')}</span>`;
}
