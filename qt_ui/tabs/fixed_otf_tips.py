"""Short bilingual help for the exact values used in Fixed OTF."""

from qt_ui.i18n import tr
from src.core.otf_fixed import FIXED_SLIDER_RANGES


_REDUX_ONLY = {"thicklines_prob", "lq_usm", "lq_usm_radius_range"}

# Effects adapt the matching random-mode descriptions to deterministic settings.
_GATES = {
    "blur_prob": ("Adoucit les contours avant le redimensionnement.", "Softens edges before resizing."),
    "second_blur_prob": ("Ajoute un second flou sur l’image déjà dégradée.", "Adds a second blur to the already degraded image."),
    "resize_prob": ("Change la résolution intermédiaire par rapport à la source HQ.", "Changes intermediate resolution relative to the HQ source."),
    "resize_prob2": ("Change la résolution intermédiaire par rapport à la taille LQ finale.", "Changes intermediate resolution relative to the final LQ size."),
    "noise_on": ("Ajoute du bruit gaussien ou Poisson.", "Adds Gaussian or Poisson noise."),
    "gray_noise_prob": ("Applique la même variation de bruit aux canaux couleur.", "Applies the same noise variation to all color channels."),
    "jpeg_prob": ("Simule les blocs et la perte de détails dus au JPEG.", "Simulates JPEG blocking and detail loss."),
    "jpeg_prob2": ("Simule une seconde compression JPEG après le redimensionnement final et le sinc.", "Simulates a second JPEG compression after the final resize and sinc filter."),
    "final_sinc_prob": ("Filtre passe-bas final à 2π/3 rad/pixel. Peut créer des oscillations autour des contours.", "Final low-pass filter at 2π/3 rad/pixel. Can create ringing around edges."),
    "thicklines_prob": ("Épaissit les traits de l’image LQ.", "Thickens lines in the LQ image."),
    "lq_usm": ("Accentue les contours de la LQ et simule les halos d’une source déjà accentuée.", "Sharpens LQ edges and simulates halos from an already sharpened source."),
    "posterize_prob": ("Réduit le nombre de niveaux par canal et crée des aplats.", "Reduces the levels per channel and flattens colors."),
    "banding_prob": ("Crée des paliers de couleur dans les dégradés.", "Creates color steps in gradients."),
    "smooth_banding_prob": ("Quantifie la luminance dans les aplats pour simuler les paliers d’encodage.", "Quantizes luma in flat areas to simulate encoder banding."),
    "smooth_banding_dark_prob": ("Quantifie les aplats en lumière linéaire pour accentuer les paliers dans les tons sombres.", "Quantizes flat areas in linear light to emphasize banding in dark tones."),
    "vhs_prob": ("Fait baver les couleurs et assombrit certaines lignes comme sur une VHS.", "Adds color bleeding and dark horizontal dropouts like a VHS tape."),
    "disc_blur_prob": ("Simule un défaut de mise au point avec un flou de type disque.", "Simulates poor focus with a disc-like blur."),
    "vignette_prob": ("Assombrit progressivement les coins de l’image.", "Gradually darkens the image corners."),
    "chroma_prob": ("Réduit la résolution des couleurs en 4:2:0 et adoucit les bords colorés.", "Reduces color resolution to 4:2:0 and softens color edges."),
    "ca_prob": ("Décale le rouge et le bleu en sens opposés, créant des franges colorées.", "Shifts red and blue in opposite directions, creating color fringes."),
    "halation_prob": ("Diffuse les hautes lumières autour des zones brillantes.", "Spreads highlights around bright areas."),
    "salt_pepper_prob": ("Ajoute des points noirs et blancs isolés selon un motif fixe.", "Adds isolated black and white specks in a fixed pattern."),
    "quantize_depth_prob": ("Ramène les couleurs à des niveaux uniformément espacés.", "Reduces colors to evenly spaced levels."),
    "coupled_optical_prob": ("Combine le flou de défocus, le vignettage et l’aberration chromatique.", "Combines defocus blur, vignetting, and chromatic aberration."),
    "coupled_vintage_prob": ("Combine les défauts VHS, le banding et le grain argentique.", "Combines VHS artifacts, banding, and film grain."),
    "aliasing_prob": ("Crée des escaliers sur les diagonales par redimensionnement au plus proche.", "Creates jagged diagonals by resizing with nearest neighbor."),
    "interlace_weave_prob": ("Décale les lignes impaires pour créer un effet de peigne.", "Shifts odd lines to create a combing effect."),
    "interlace_flicker_prob": ("Alterne lignes claires et sombres comme une source CRT entrelacée.", "Alternates light and dark lines like an interlaced CRT source."),
    "interlace_blend_prob": ("Mélange deux champs décalés pour créer une image fantôme.", "Blends two offset fields to create ghosting."),
    "film_grain_prob": ("Ajoute un grain fixe surtout visible dans les tons moyens.", "Adds fixed film grain most visible in midtones."),
    "oversharp_prob": ("Crée des halos sur les contours par accentuation excessive.", "Creates edge halos through excessive sharpening."),
    "scanlines_prob": ("Assombrit une ligne sur plusieurs pour simuler un écran CRT.", "Darkens every few lines to simulate a CRT display."),
    "screentone_prob": ("Applique une trame de points d’impression manga.", "Applies a manga print dot pattern."),
    "dithering_prob": ("Réduit la palette avec ou sans trame selon l’algorithme choisi.", "Reduces the palette with or without dithering, depending on the algorithm."),
    "pixelate_prob": ("Regroupe les pixels en blocs visibles.", "Groups pixels into visible blocks."),
    "sin_prob": ("Ajoute une ondulation de luminosité de type interférence analogique.", "Adds an analog-like sinusoidal brightness ripple."),
    "subsampling_prob": ("Réduit la résolution des couleurs selon un format et une matrice YUV.", "Reduces color resolution using a selectable format and YUV matrix."),
    "color_level_prob": ("Modifie les noirs, les blancs et les tons moyens.", "Adjusts blacks, whites, and midtones."),
    "wtp_halo_prob": ("Amplifie les hautes fréquences pour produire des halos de contour.", "Boosts high frequencies to produce edge halos."),
    "saturation_prob": ("Rend les couleurs plus vives ou plus grises.", "Makes colors more vivid or more muted."),
    "shift_prob": ("Décale toute l’image et fait réapparaître les pixels au bord opposé.", "Shifts the whole image and wraps pixels around the opposite edge."),
    "dct_block_prob": ("Quantifie des blocs DCT pour imiter les artefacts d’un codec vidéo.", "Quantizes DCT blocks to mimic video codec artifacts."),
}

_GATE_ADVICE = {
    "blur_prob": ("activé pour une légère perte de netteté", "on for mild softening"),
    "resize_prob": ("activé pour simuler un redimensionnement en amont", "on to mimic an earlier resize"),
    "resize_prob2": ("désactivé si la source a subi un seul redimensionnement", "off for a source with a single resize"),
    "noise_on": ("désactivé pour un master propre", "off for a clean master"),
    "gray_noise_prob": ("activé si le bruit visible est monochrome", "on when the visible noise is monochrome"),
    "jpeg_prob": ("activé à qualité élevée pour une source JPEG", "on at high quality for a JPEG source"),
    "jpeg_prob2": ("activé à qualité élevée si la source a été recompressée", "on at high quality for a recompressed source"),
    "final_sinc_prob": ("désactivé sauf si les contours présentent du ringing", "off unless edges show ringing"),
    "smooth_banding_prob": ("activé pour des aplats qui présentent déjà des paliers", "on for sources with banding in flat areas"),
    "smooth_banding_dark_prob": ("activé si les dégradés sombres présentent des paliers", "on for visible banding in dark gradients"),
    "chroma_prob": ("activé pour simuler une source 4:2:0", "on to mimic a 4:2:0 source"),
    "subsampling_prob": ("activé avec 4:2:0 et 709 pour une source HD", "on with 4:2:0 and 709 for an HD source"),
}

_SAME_GATE = {"noise_on2": "noise_on", "gray_noise_prob2": "gray_noise_prob"}


# (FR effect, EN effect, FR unit, EN unit, suggested value for 2x anime)
_VALUES = {
    "blur_sigma": ("Écart-type du flou. Plus il est élevé, plus les traits s’adoucissent.", "Blur standard deviation. Higher values soften lines more.", "px", "px", 1.0),
    "blur_sigma2": ("Écart-type du second flou. Une petite valeur préserve les contours.", "Second blur standard deviation. A small value preserves edges.", "px", "px", 0.8),
    "blur_kernel_size": ("Largeur du noyau de flou. Une grande taille couvre plus de pixels.", "Blur kernel width. Larger kernels cover more pixels.", "px (impair)", "px (odd)", 17),
    "resize_range": ("Multiplie la largeur et la hauteur de l’image HQ.", "Multiplies the width and height of the HQ image.", "×", "×", 0.75),
    "resize_range2": ("Multiplie la largeur et la hauteur de la cible LQ.", "Multiplies the width and height of the LQ target.", "×", "×", 0.75),
    "noise_strength": ("Contrôle le grain ajouté par le bruit gaussien ou Poisson.", "Controls the grain added by Gaussian or Poisson noise.", "σ sur 8 bits / facteur Poisson", "8-bit σ / Poisson factor", 1.0),
    "jpeg_range": ("Règle la qualité JPEG. Une valeur basse rend les blocs plus visibles.", "Sets JPEG quality. Lower values make blocks more visible.", "indice de qualité", "quality index", 85),
    "jpeg_range2": ("Règle la qualité du JPEG appliqué après le redimensionnement final.", "Sets JPEG quality after the final resize.", "indice de qualité", "quality index", 90),
    "final_kernel_range": ("Fixe la largeur du filtre qui peut créer du ringing autour des traits.", "Sets the width of the filter that can create ringing around lines.", "px (impair)", "px (odd)", 17),
    "lq_usm_radius_range": ("Fixe le rayon du flou interne de l’USM. Plus grand, il élargit les halos.", "Sets the radius of the USM’s internal blur. Larger values widen halos.", "px", "px", 9),
    "posterize_bits_range": ("Réduit la précision de chaque canal. Moins de bits donnent des aplats plus visibles.", "Reduces channel precision. Fewer bits make color steps more visible.", "bits/canal", "bits/channel", 7),
    "banding_levels_range": ("Fixe le nombre de niveaux de couleur. Moins de niveaux rendent les paliers plus visibles.", "Sets the number of color levels. Fewer levels make banding more visible.", "niveaux/canal", "levels/channel", 128),
    "smooth_banding_levels_range": ("Fixe le nombre de niveaux de luminance dans les aplats. Plus de niveaux affinent les paliers.", "Sets the number of luma levels in flat areas. More levels make the steps finer.", "niveaux de luminance", "luma levels", 128),
    "vhs_strength_range": ("Dose les bavures colorées et les pertes de lignes VHS.", "Controls VHS color bleeding and line dropouts.", "sans unité", "unitless", 0.1),
    "disc_blur_radius_range": ("Règle le rayon du flou de défocus. Un grand rayon efface les détails fins.", "Sets the defocus radius. A larger radius erases fine details.", "px", "px", 2.0),
    "vignette_strength_range": ("Dose l’assombrissement maximal dans les coins.", "Controls the maximum darkening in the corners.", "fraction", "fraction", 0.2),
    "vignette_radius_range": ("Détermine où commence l’assombrissement en partant du centre.", "Sets where the darkening begins, measured from the center.", "fraction du rayon centre-coin", "fraction of center-to-corner distance", 0.75),
    "ca_shift_range": ("Règle le décalage opposé du rouge et du bleu.", "Sets the opposing shifts of red and blue.", "px", "px", 1),
    "halation_strength_range": ("Dose le halo diffusé par les zones lumineuses.", "Controls the glow spread by bright areas.", "sans unité", "unitless", 0.05),
    "salt_pepper_amount_range": ("Définit la part des pixels remplacés par du noir ou du blanc.", "Sets the share of pixels replaced with black or white.", "fraction des pixels", "fraction of pixels", 0.001),
    "quantize_depth_bits_range": ("Fixe la profondeur cible. Moins de bits accentuent les paliers.", "Sets the target depth. Fewer bits make quantization steps stronger.", "bits/canal", "bits/channel", 7),
    "aliasing_scale_range": ("Réduit puis réagrandit l’image. Un facteur plus bas accentue les escaliers.", "Shrinks and enlarges the image. A lower factor makes jagged edges stronger.", "×", "×", 0.85),
    "interlace_weave_strength_range": ("Dose le mélange des lignes impaires décalées et l’effet de peigne.", "Controls the blend of shifted odd lines and the resulting combing.", "fraction", "fraction", 0.25),
    "interlace_flicker_strength_range": ("Dose l’écart de luminosité entre lignes paires et impaires.", "Controls the brightness difference between even and odd lines.", "fraction", "fraction", 0.1),
    "interlace_blend_strength_range": ("Dose la visibilité de l’image fantôme due au mélange de champs.", "Controls the visibility of ghosting from field blending.", "sans unité", "unitless", 0.3),
    "film_grain_strength_range": ("Dose le grain argentique dans les tons moyens.", "Controls film grain in the midtones.", "sans unité", "unitless", 0.03),
    "film_grain_size_range": ("Règle la taille du grain. 1 donne un grain fin.", "Sets grain size. 1 gives fine grain.", "px", "px", 1),
    "oversharp_strength_range": ("Dose les halos créés par la suraccentuation.", "Controls halos caused by oversharpening.", "sans unité", "unitless", 0.5),
    "scanlines_strength_range": ("Dose l’assombrissement des lignes CRT.", "Controls how much CRT scanlines darken.", "fraction", "fraction", 0.2),
    "scanlines_spacing_range": ("Règle l’écart entre deux lignes CRT sombres.", "Sets the spacing between dark CRT scanlines.", "lignes", "lines", 4),
    "screentone_dot_size": ("Règle la taille de la cellule de trame.", "Sets the halftone grid cell size.", "px", "px", 7),
    "screentone_angle": ("Tourne la grille de trame pour modifier l’orientation des points.", "Rotates the halftone grid to change the dot alignment.", "°", "°", 45.0),
    "dithering_color_ch": ("Fixe le nombre de niveaux par canal de la palette réduite.", "Sets the levels per channel in the reduced palette.", "niveaux/canal", "levels/channel", 8),
    "pixelate_size": ("Règle la largeur des blocs de pixelisation.", "Sets the width of the pixelation blocks.", "px", "px", 2),
    "sin_shape": ("Fixe la longueur d’une période de l’ondulation. Plus elle est grande, plus les bandes sont larges.", "Sets the ripple period. A longer period gives wider bands.", "px", "px", 350.0),
    "sin_alpha": ("Dose le contraste de l’ondulation lumineuse.", "Controls the contrast of the brightness ripple.", "sans unité", "unitless", 0.1),
    "sin_bias": ("Décale la phase de l’ondulation et la position des bandes.", "Shifts the ripple phase and the position of its bands.", "× π rad", "× π rad", 1.0),
    "color_level_high": ("Fixe le niveau de sortie des blancs. Une valeur basse atténue les hautes lumières.", "Sets the white output level. A lower value dims highlights.", "niveau 8 bits", "8-bit level", 250.0),
    "color_level_low": ("Fixe le niveau de sortie des noirs. Une valeur haute éclaircit les ombres.", "Sets the black output level. A higher value lifts shadows.", "niveau 8 bits", "8-bit level", 5.0),
    "color_level_gamma": ("Remodèle les tons moyens. Au-dessus de 1, ils s’éclaircissent.", "Remaps midtones. Values above 1 brighten them.", "sans unité", "unitless", 1.05),
    "wtp_halo_strength": ("Dose l’accentuation qui rend les halos visibles autour des traits.", "Controls the sharpening that makes halos visible around lines.", "sans unité", "unitless", 0.1),
    "wtp_halo_radius": ("Règle la largeur de la zone affectée autour des contours.", "Sets the width of the affected area around edges.", "px", "px", 3),
    "saturation_range": ("Règle la vivacité des couleurs. 1 conserve la saturation d’origine.", "Controls color vividness. 1 preserves the original saturation.", "×", "×", 1.05),
    "shift_range": ("Fixe le décalage de l’image le long de l’axe choisi.", "Sets how far the image shifts along the chosen axis.", "px", "px", 1),
    "dct_block_quality_range": ("Règle la quantification DCT. Une qualité basse accentue les blocs.", "Controls DCT quantization. Lower quality makes blocks more visible.", "indice de qualité", "quality index", 50.0),
    "dct_block_size_range": ("Règle la largeur d’un bloc DCT. 4 simule un petit bloc de codec vidéo.", "Sets DCT block width. 4 mimics a small video codec block.", "px", "px", 4),
    "dct_block_chroma_scale_range": ("Fixe la quantification des couleurs par rapport à la luminance.", "Sets chroma quantization relative to luma.", "×", "×", 2.0),
}

_SAME_VALUE = {"blur_kernel_size2": "blur_kernel_size", "noise_strength2": "noise_strength"}


# (FR effect, EN effect, suggested option, optional FR and EN caveat)
_CHOICES = {
    "kernel_type": ("Choisit le profil spatial du flou autour des traits.", "Selects the spatial blur profile around lines.", "iso"),
    "resize_mode": ("Règle le lissage ou la pixellisation lors du redimensionnement intermédiaire.", "Controls smoothing or pixelation during the intermediate resize.", "bicubic"),
    "resize_mode3": ("Règle le rendu des contours au redimensionnement vers la résolution LQ finale.", "Controls edge rendering when resizing to the final LQ resolution.", "bicubic"),
    "noise_type": ("Le bruit gaussien est uniforme en intensité. Le bruit Poisson dépend du signal.", "Gaussian noise has uniform strength. Poisson noise depends on the signal.", "gaussian"),
    "screentone_dot_type": ("Choisit la forme des points de la trame.", "Selects the shape of the halftone dots.", "circle",
                           "Les deux moteurs rendent ellipse comme circle.", "Both engines render ellipse the same as circle."),
    "screentone_color_space": ("Sélectionne l’espace couleur de la trame.", "Selects the halftone color space.", "rgb",
                              "Les deux moteurs ignorent ce choix et calculent la trame à partir de la luminance.", "Both engines ignore this choice and compute the pattern from luma."),
    "dithering_type": ("ordered applique une trame de Bayer. quantize arrondit les couleurs.", "ordered applies a Bayer pattern. quantize rounds colors.", "ordered"),
    "sin_orientation": ("Choisit l’axe selon lequel la luminosité de l’ondulation varie.", "Selects the axis along which ripple brightness varies.", "horizontal"),
    "subsampling_format": ("Fixe la résolution relative de la couleur. 4:2:0 réduit les deux axes.", "Sets relative color resolution. 4:2:0 reduces it on both axes.", "4:2:0"),
    "subsampling_yuv": ("Choisit la matrice RGB → YUV. 601 correspond à la SD, 709 à la HD et 2020 à l’UHD.", "Selects the RGB → YUV matrix. 601 is for SD, 709 for HD, and 2020 for UHD.", "709"),
    "shift_axis": ("Choisit la direction du décalage de l’image.", "Selects the direction of the image shift.", "horizontal"),
    "dct_block_yuv": ("Choisit la matrice RGB → YCbCr avant la DCT. 709 correspond aux sources HD.", "Selects the RGB → YCbCr matrix before DCT. 709 matches HD sources.", "709"),
}

_SAME_CHOICE = {"kernel_type2": "kernel_type", "resize_mode2": "resize_mode", "noise_type2": "noise_type"}


def fixed_gate_tip(key):
    key = _SAME_GATE.get(key, key)
    advice = _GATE_ADVICE.get(key, ("désactivé sur une source propre", "off for a clean source"))
    return _tip(key, tr(*_GATES[key]), tr("Arrêt / Marche", "Off / On"), tr(*advice))


def fixed_value_tip(key):
    effect_fr, effect_en, unit_fr, unit_en, suggested = _VALUES[_SAME_VALUE.get(key, key)]
    lo, hi, _ = FIXED_SLIDER_RANGES[key]
    span = tr("Curseur ", "Slider ") + f"{_number(lo)}–{_number(hi)} {tr(unit_fr, unit_en)}"
    return _tip(key, tr(effect_fr, effect_en), span, _number(suggested))


def fixed_choice_tip(key, choices):
    effect_fr, effect_en, suggested, *note = _CHOICES[_SAME_CHOICE.get(key, key)]
    return _tip(key, tr(effect_fr, effect_en), " / ".join(choices), suggested, tr(*note) if note else "")


def _number(value):
    text = f"{value:g}"
    return tr(text.replace(".", ","), text)


def _tip(key, effect, options, suggested, note=""):
    lines = [effect, options + ".", tr("Anime 2× · ", "2× anime · ") + suggested + "."]
    if key in _REDUX_ONLY:
        lines.append(tr("NeoSR ignore ce réglage.", "NeoSR ignores this setting."))
    if note:
        lines.append(note)
    return "\n".join(lines)
