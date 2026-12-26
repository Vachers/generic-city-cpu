# Bursa 1900 — how to theme this city later

The renderer is generic on purpose.  A Bursa 1900 film would reuse the engine and swap the
city plan, palette and sky moods.  Short map from the reference film (city-after-dark) to a
Bursa equivalent:

| Reference beat | Bursa 1900 replacement |
| --- | --- |
| Skyline at dusk | Ulu Cami domes + minarets, Koza Han courtyard roofs, Uludağ behind |
| River bend | Gökdere / Nilüfer stream with stone bridges (Irgandı-style) |
| Waterfront at night | Setbaşı / Çekirge baths, lanterns on the stream |
| Boulevard in rain | Atatürk Caddesi line of timber-framed houses, wet cobbles |
| Arcade street | Covered bazaar / Koza Han arcade with oil lamps, silk stalls |
| Moon over the river | Same river, cypress grove, mosque silhouettes |
| Morning over the city | Low roofs, cypress trees, smoke from chimneys |

Concrete work items when we get there:

1. **Palette** (`city/materials.py`): ochre/cream plaster, dark timber frames, terracotta tile,
   lead domes, warm oil-lamp glow.  Replace glass towers with plastered masonry.
2. **City plan** (`city/city.py`): narrower streets, irregular parcels, low 1-2 storey houses
   with cantilevers (cumba), mosque + minaret + dome landmarks, han courtyards, cypress rows.
3. **Lights**: replace electric street lamps with oil lamps and shop lanterns (smaller radius,
   warmer colour, lower power).  Windows lit by oil/kerosene: dimmer, orange, irregular.
4. **Sky moods** (`city/sky.py`): keep dusk/violet/moon/morning but push to a dusty, warmer
   palette; fewer stars if there is smoke.
5. **Shots** (`city/film.py`): reuse the S01..S07 camera grammar; adjust coordinates to the
   river/boulevard/mosque of the new plan.
6. **People / animals** (optional): the reference film has simple walkers; here add a few
   fez/turban silhouettes and horses as small SDF primitives (capsule + box + cylinder).

The engine makes no assumption about the city being modern: only material ids, generator code
and camera positions change.
