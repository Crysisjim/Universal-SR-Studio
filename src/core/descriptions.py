# --- LISTE DES PARAMÈTRES EXCLUSIFS À TRAINNER-REDUX ---
REDUX_ONLY_FIELDS = [
    "use_compile", "compile_mode", "fast_matmul", "amp_bf16", "adaptive_d", 
    "ema_decay", "ema_switch_iter", "use_moa", "moa_debug", "lq_usm", 
    "thicklines_prob", "format_input", "format_output"
]

# --- GROUPEMENT PAR FAMILLES ---
ARCH_FAMILIES = {
    "✨ Recommended (NeoSR)": ["omnisr", "swinir", "hat", "dat", "span"],
    "🚀 Lightweight / Fast": ["span", "span_s", "spanplus", "compact", "ultracompact", "realcugan", "safmn", "lmlt", "plksr", "realplksr"],
    "🤖 Transformers (Heavy)": ["hat", "hat_l", "hat_m", "hat_s", "dat", "dat_2", "dat_light", "dat_s", "swinir", "swinir_l", "swinir_m", "swinir_s", "srformer", "srformerv2", "drct", "drct_l", "drct_xl"],
    "🎨 GAN / Restoration": ["esrgan", "esrgan_lite", "rcan", "rcan_l", "rcan_unshuffle", "artcnn_r16f96", "artcnn_r8f48", "artcnn_r3f24", "cugan"],
    "🎞️ Video / Temporal": ["tscunet", "temporalspan", "temporalspanv2", "tfdat", "tfdatv2"],
    "📦 Others": ["atd", "atd_light", "cfsr", "craft", "dct", "dctlsa", "ditn", "ditn_real", "eimn", "eimn_a", "eimn_l", "elan", "elan_light", "emt", "esc", "escrealm", "escrealm_xl", "fdat", "fdat_light", "fdat_xl", "flexnet", "metaflexnet", "gaterv3", "grl_b", "grl_s", "grl_t", "hasn", "hit_sir", "hit_sng", "hit_srf", "hma", "krgn", "lkfmixer_b", "lkfmixer_l", "lkfmixer_t", "man", "man_light", "man_tiny", "metagan3", "moesr", "moesr2", "mosr", "mosr_t", "mosrv2", "msdan", "plainusr", "rgt", "rgt_s", "rtmosr", "rtmosr_l", "rtmosr_ul", "scunet_aaf6aa", "sebica", "sebica_mini", "seemore_t", "swin2sr_l", "swin2sr_m", "swin2sr_s"]
}

# --- INFOBULLES (TOOLTIPS) ---
TOOLTIPS = {
    # ================= GÉNÉRAL =================
    "name": "Nom de l'expérience.\nCrée un dossier dans 'experiments/'.\nConseil : Utilisez un préfixe comme '4x_MonModele'.",
    "engine": "Moteur d'entraînement.\n- TraiNNer-Redux : Recommandé (Développement actif, le plus avancé).\n- NeoSR : Alternatif (stable, bonne compatibilité).",
    "scale": "Facteur d'agrandissement.\nDoit correspondre exactement à la différence de taille entre vos dossiers LQ et HQ.",
    "use_gan": "Active le mode GAN (Adversarial).\n[+] Avantage : Textures réalistes, détails fins.\n[-] Risque : Hallucinations, artefacts, instabilité.",
    "manual_seed": "Graine aléatoire (Seed).\nFixe le hasard pour avoir des résultats reproductibles.\n- 10 : Standard.\n- Random : Change à chaque fois.",
    
    # ================= DATASETS =================
    "dataroot_gt": "Dossier HQ (Ground Truth).\nImages de référence parfaite (PNG/JPG).",
    "dataroot_lq": "Dossier LQ (Low Quality).\nSi vide, le logiciel générera le LQ à la volée (OTF) mais c'est plus lent.",
    "val_gt": "Dossier HQ pour la validation.\nUtilisé pour calculer le PSNR/SSIM pendant l'entraînement.",
    "val_lq": "Dossier LQ pour la validation.\nDoit correspondre aux fichiers du dossier Val HQ.",
    "val_freq": "Fréquence de validation (toutes les N itérations).\n[+] Plus haut (10000+) : Entraînement plus rapide (moins d'interruptions).\n[-] Plus bas (1000-5000) : Suivi fin des courbes PSNR/SSIM et détection précoce des problèmes.\n[Conseil] 5000 pour un suivi normal, 1000 pour déboguer.",
    "tile": "Taille de découpe (Tiling) pour la validation.\nImportant pour éviter les erreurs 'Out of Memory' sur les grandes images.\n- 0 : Image entière.\n- 200 : Recommandé.",
    "resume_state": "Fichier .state pour reprendre un entraînement.\nUtile après un crash ou pour continuer un modèle.",
    "pretrain_model": "Fichier .pth pour le Transfer Learning.\nCommencer avec un modèle déjà entraîné accélère grandement les résultats.",
    "dataset_mode": "Mode de Dataset.\n\n• OTF : Génère les dégradations (bruit, flou, JPEG...) à la volée depuis\n  vos images HQ uniquement. Recommandé pour la généralisation.\n  → Fournir : dossier Train HQ (GT) seulement.\n\n• Bicubic : Désactive les dégradations OTF. Sous-échantillonnage\n  bicubic simple. Vous devez préparer vos paires HQ/LQ vous-même.\n  → Fournir : dossier Train HQ (GT) ET Train LQ obligatoires.\n  → Idéal pour : datasets anime propres, benchmarks classiques (DIV2K×4).\n\n• Paired : Dossiers HQ et LQ pré-calculés avec dégradations réelles.\n  → Fournir : dossier Train HQ (GT) ET Train LQ obligatoires.",
    "eco_mode": "ECO Training Mode (Efficient Contrastive Optimization, AAAI 2024).\n\nPrincipe : En début d'entraînement, le moteur utilise votre modèle\nde référence pour générer des LR 'propres', puis les blende\nprogressivement avec vos vraies LR dégradées.\n  α=0 (départ) → LR de référence (sortie pretrain)\n  α=1 (fin)     → LR originales (vraies dégradations)\n\nEFFET : Réduction des artefacts liés au gap distribution train↔inférence.\nPARTICULIÈREMENT efficace pour fine-tuner un modèle existant vers\nde vraies dégradations complexes.\n\n[!] TraiNNer-Redux uniquement.\n[!] Nécessite un modèle pretrain dans le champ 'Pretrain Model'.",
    "eco_pretrain_path": "Modèle de RÉFÉRENCE pour ECO (.pth ou .safetensors).\n\n→ Utilisez le MÊME fichier que votre 'Pretrain Model'.\n   C'est VOTRE modèle déjà entraîné, pas un fichier du repo ECO.\n   Le repo ECO ne fournit pas de poids — c'est une technique de training.\n\nExemple : vous fine-tunez 4xAnime.pth → mettez 4xAnime.pth ICI aussi.\nLe moteur utilise ses sorties comme LR de référence en début d'entraînement.",

    # --- AUGMENTATIONS ---
    "aug_mixup": "MixUp : Mélange deux images par transparence.\nAide le réseau à comprendre les transitions douces.",
    "aug_cutmix": "CutMix : Colle un carré d'une image A sur une image B.\nForce le réseau à regarder l'image entière, pas juste des zones faciles.",
    "aug_resizemix": "ResizeMix : Redimensionne une image et la colle dans une autre.\nVariante plus stable de CutMix.",
    "aug_cutblur": "CutBlur : Colle une zone Basse Qualité (LQ) sur la Haute Qualité (HQ).\nApprend au réseau à gérer les zones mixtes net/flou. Très puissant.",
    "moa_debug": "Sauvegarde les images avant/après augmentation dans 'debug/moa/'.\nUtile pour vérifier visuellement que les augmentations sont bien appliquées.\n[!] Génère beaucoup de fichiers — désactiver après vérification.",
    "moa_debug_limit": "Nombre max d'itérations pour lesquelles les images debug sont sauvegardées.\nDéfaut : 100 — au-delà, la sauvegarde s'arrête automatiquement.",



    # ================= HYPERPARAMÈTRES (ENTRAÎNEMENT) =================
    "batch_size": "Nombre d'images traitées en même temps par le GPU.\nCe qui compte pour la stabilité, c'est le batch EFFECTIF = batch × Accumulate : visez au moins 32 (conseil des auteurs de traiNNer / Janai). En dessous, les gradients sont bruités et la convergence est très lente.\nÀ VRAM égale, préférez un patch plus grand et montez Accumulate plutôt que le batch.\n(1080 Ti : batch 4 à 8 + Accumulate 4 à 8.)",
    "patch_size": "Taille des morceaux d'images (Crops) vus par le réseau.\n[+] Plus haut (96, 128) : Meilleure cohérence globale, apprends les structures larges.\n[-] Plus bas (32, 48, 64) : Économise la VRAM, focalisé sur les textures locales.\n[!] Doit être multiple de la Window Size.",
    "total_iter": "Durée de vie de l'entraînement.\n- Finetuning : 50k - 150k.\n- From Scratch : 300k - 500k+.",
    "warmup_iter": "Itérations de chauffe.\nMonte progressivement le Learning Rate de 0 à la valeur cible.\n- -1 : Désactivé (Standard).\n- 5000 : Recommandé pour stabiliser les gros modèles.",
    "pixel_reduction": "Méthode de réduction de la Loss.\n- Mean : Moyenne des erreurs (Standard, Stable).\n- Sum : Somme des erreurs (Plus agressif, gradients plus forts).",
    "pixel_criterion": "Type de fonction de perte pixel.\n\n--- NeoSR ---\n* L1Loss : Erreur absolue. Donne des images légèrement floues mais stables.\n* MSELoss (L2) : Erreur quadratique. Encore plus lissé que L1. Peut créer des artefacts de saturation.\n* HuberLoss : Hybride L1/L2 (robuste aux outliers). Recommandé pour NeoSR.\n* chc : Clipped Huber + Cosine Similarity. Meilleure cohérence des couleurs. NeoSR uniquement.\n\n--- TraiNNer-Redux ---\n* charbonnierloss : L1 lissé autour de zéro. Recommandé Redux (défaut).\n* l1loss : Erreur absolue standard.\n* mseloss : Erreur quadratique standard.\n\n[Recommandation] NeoSR : HuberLoss ou chc. Redux : charbonnierloss.",
    "accumulate": "Accumulation de gradients : additionne N mini-batchs avant chaque mise à jour.\nBatch effectif = batch × Accumulate. Visez ≥ 32 (ex. batch 8 × 4).\nCoûte du temps, pas de VRAM : c'est le moyen d'atteindre un gros batch sur une petite carte.",
    "match_lq_colors": "Correction colorimétrique.\nForce l'histograme du LQ à correspondre au GT avant l'entraînement.\nCorrige les sources aux couleurs délavées.\n\n[!] NeoSR uniquement.",
    
    "optim_g": "Algorithme d'optimisation (Le cerveau de l'apprentissage).\n\n--- NeoSR ---\n* Adam / AdamW : Standard, robuste. lr=5e-4, betas=[0.9, 0.99].\n* NAdam : Adam + Nesterov momentum. Convergence plus rapide.\n* Adan : State-of-the-Art. 3 betas, lr=5e-4. Un peu plus lourd VRAM mais excellent.\n* AdamW_Win : Variante Winograd, mode 'win2'. Expérimental.\n* AdamW_SF / Adan_SF : Schedule-Free ! Pas besoin de scheduler.\n  [!] Mettre schedule_free=true OBLIGATOIREMENT.\n* SOAP_SF : Préconditionné (Gap-Aware). lr=1e-3 recommandé.\n\n--- TraiNNer-Redux ---\n* Adam / AdamW / NAdam / RAdam / SGD : Optimiseurs PyTorch standard.\n* Adadelta / Adagrad : Adaptatifs, taux d'apprentissage par paramètre. Rarement utilisés.\n\n[+] Plus haut le lr → convergence rapide mais instable.\n[-] Plus bas le lr → stable mais lent.",
    "scheduler": "Stratégie de réduction du Learning Rate.\n\n--- NeoSR ---\n* MultiStepLR : Baisse le LR par paliers (milestones). Classique.\n* CosineAnnealing : Descente en cosinus vers eta_min. Excellent pour le finetuning.\n* CosineAnnealingRestart : Cosinus + remontées périodiques.\n* CyclicLR / OneCycleLR : Oscillation entre bornes.\n[!] Inutile avec les optimiseurs _SF (Schedule-Free).\n\n--- TraiNNer-Redux ---\n* MultiStepLR / StepLR : Paliers fixes.\n* CosineAnnealingLR : Descente cosinus.\n* ExponentialLR : Décroissance exponentielle (gamma^epoch).\n* ReduceLROnPlateau : Baisse le LR quand la loss stagne.",
    "lr": "Vitesse d'apprentissage (Learning Rate).\n[+] Plus haut (1e-3, 5e-4) : Convergence rapide, risque de divergence (Loss qui explose).\n[-] Plus bas (1e-4, 5e-5) : Apprend lentement mais plus précis pour le finetuning.\n\nValeurs recommandées :\n- From Scratch : 5e-4\n- Finetuning depuis un pretrain : 1e-4 à 5e-5\n- Phase GAN (après PSNR) : 1e-4",
    "save_freq": "Fréquence de sauvegarde automatique (.pth).\nEx: 5000 = Sauvegarde toutes les 5000 itérations.\n[+] Plus fréquent : Reprises plus granulaires, moins de perte en cas de crash.\n[-] Plus fréquent : Disque plus sollicité, dossier experiments plus lourd.",
    "save_img": "Sauvegarde des images de validation sur le disque.\nPermet de voir visuellement les progrès dans le dossier 'visualization'.\n[+] True : Pratique pour auditer la qualité visuellement.\n[-] True : Peut générer beaucoup de fichiers (~100KB par image × freq).",
    "milestones": "Pour MultiStepLR : Itérations où le LR est divisé par gamma.\nEx: '75000, 112500' pour un entraînement de 150k.\nRègle générale : 50% et 75% du total_iter.",

    # ================= SYSTÈME / AVANCÉ =================
    "use_amp": "Automatic Mixed Precision.\n\n--- NeoSR ---\n[!] False OBLIGATOIRE sur GTX 1080 Ti (Pascal) — FP16 instable/crashs.\n[+] FP16 accélère sur RTX 2000/3000/4000.\n\n--- TraiNNer-Redux ---\n[+] Test historique avec PyTorch 2.7 : AMP FP16 à 9.4 it/s sur Pascal (sm_61).\n[+] BF16 donne +30% boost sur RTX 3000+ (Tensor Cores).\n[+] BF16 fonctionne aussi sur Pascal sans compile (mode bf16_nocl).\n[!] Différence NeoSR vs Redux : Redux gère mieux l'AMP FP16 sur les vieilles cartes.",
    "bfloat16": "Format BF16 (Brain Float).\n[+] True : Meilleure stabilité que FP16.\n[+] RTX 3070 Ti Laptop bench : ultracompact 7.15 it/s (fp16) → 9.33 it/s (bf16) = +30% via Tensor Cores.\n[-] Ne fonctionne QUE sur RTX 3000/4000 (Ampere+) en mode natif.\n[i] Sur Pascal : bf16_nocl (sans compile) fonctionne à vitesse normale.",
    "grad_clip": "Gradient Clipping.\nCoupe les valeurs extrêmes pour éviter les erreurs NaN (Not a Number).\nIndispensable pour les GANs instables.",
    "grad_clip_max_norm": "Seuil Max Norm du Gradient Clipping.\nLes gradients dont la norme dépasse cette valeur sont réduits proportionnellement.\n→ 100 : standard, protège contre les pics violents (SparkLoss, GAN multi-loss).\n→ 1.0 : très agressif, adapté aux modèles très instables.\n→ Plus élevé = moins restrictif, plus permissif.\nDéfaut : 100.",
    "deterministic": (
        "Mode Déterministe (torch.use_deterministic_algorithms).\n\n"
        "[+] Reproductibilité exacte : même seed → même résultat à chaque run.\n"
        "[-] Ralentit l'entraînement de 5 à 20% (certaines ops CUDA n'ont pas d'impl. déterministe).\n"
        "[-] Warnings 'does not have a deterministic implementation' dans les logs (warn_only=True).\n\n"
        "--- TraiNNer-Redux ---\n"
        "Contrôlé par le champ 'deterministic: true/false' dans le YAML.\n\n"
        "--- NeoSR ---\n"
        "Activé automatiquement quand manual_seed est défini dans le TOML.\n"
        "Pour désactiver : retirer manual_seed du fichier option.\n\n"
        "⚠️ Ne pas activer en production — réservé aux tests de reproductibilité."
    ),
    "ema": "Exponential Moving Average : garde une version « lissée » du modèle (net_g_ema), moyenne des poids sur environ 1 / (1 − decay) itérations.\n\nValeur libre entre 0 et 1 (0 = pas d'EMA, case EMA décochée) :\n• 0.99 → ~100 it : suit le modèle de près, lisse peu\n• 0.995 → ~200 it : intermédiaire\n• 0.999 → ~1 000 it : défaut (BasicSR / traiNNer)\n• 0.9995 → ~2 000 it : plus lisse, pour les longs runs\n• 0.9999 → ~10 000 it : très lisse, utile seulement sur des centaines de milliers d'itérations\n\nPlus le decay est haut, plus c'est stable mais plus la micro-texture peut s'adoucir (surtout en GAN / anime). Redux démarre avec un decay plus faible (ema_power 0.75) qui monte vers cette valeur.\nAstuce : comparez net_g et net_g_ema (outil Comparateur), ou 0 / 0.99 / 0.999 sur un même run court.",
    "use_tb_logger": "Active les logs TensorBoard.\nPermet de voir les courbes de Loss, PSNR et les images de validation.",
    "auto_tensorboard": "Lance automatiquement TensorBoard au démarrage de l'entraînement.\nOuvre http://localhost:6006 dans votre navigateur pour voir les courbes en temps réel.\n[+] Monitoring passif sans quitter l'application.\n[-] Consomme un peu de RAM (~100 MB).",
    "auto_ngrok": "Lance un tunnel Ngrok public pour TensorBoard.\nPermet de voir les graphiques depuis n'importe quel appareil (téléphone, tablette).\nNécessite que Ngrok soit installé et configuré (ngrok config add-authtoken...).\n[!] L'URL change à chaque démarrage.",
    "port_tb": "Port pour le serveur TensorBoard (Défaut : 6006).\nChangez-le si le port est déjà occupé par un autre service.",
    "port_ngrok": "Port local ciblé par Ngrok (Doit correspondre au port TB).",
    "num_gpu": "Nombre de cartes graphiques utilisées.\n- 1 : Standard.\n- auto : Tente d'utiliser toutes les cartes disponibles (Expérimental).",
    "fast_matmul": "Active la précision TF32 (Tensor Float 32) via torch.backends.cuda.matmul.fp32_precision.\n[+] Accélère l'entraînement sur RTX 3000/4000 (ampere+).\n[-] Perte infime de précision (invisible en SR).\n\n⚠️ Avec l’ancien runtime PyTorch 2.7, le réglage a échoué sur GTX 1080 Ti (attribut fp32_precision absent) et sur RTX 3070 Ti Laptop.",
    "compile": "Torch Compile (torch.compile).\n[+] Compilation JIT du modèle — gain de vitesse réel à l'inférence.\n[-] Requiert Triton — absent sur Windows natif.\n\n⚠️ Sur Windows : torch.compile échoue systématiquement :\n   'torch.compile requires triton'\n   → Désactivé automatiquement sur Windows.\n[i] Fonctionne sur Linux / WSL2 avec PyTorch + Triton installé.\n[i] Temps de démarrage +30-60s au premier run (compilation CUDA).",

    # ================= OPTIMISATION (TRAIN) =================
    "sam": "Sharpness-Aware Minimization (SAM).\nCherche les zones 'plates' de la Loss pour une généralisation parfaite.\n[+] Résultats souvent meilleurs sur le set de test.\n[-] Entraînement 2x plus lent (fait 2 calculs par itération).",
    "sam_init": "Itération à partir de laquelle activer SAM.\nConseil : Activer après 50% de l'entraînement.",
    "eco": "Efficient Computing Optimization.\n[+] Réduit la consommation VRAM/Calcul périodiquement.\n[-] Peut légèrement perturber la convergence finale.",
    "eco_init": "Itération de début pour le mode ECO.",
    "schedule_free": "Mode Schedule-Free (Adan/AdamW).\nL'optimiseur gère lui-même le Learning Rate.\n[+] Plus besoin de régler le Scheduler/Milestones.\n[-] Moins de contrôle sur la fin de l'entraînement.",
    "warmup_steps": "Pas de chauffe interne à l'optimiseur.\nDifférent du 'Warmup Iter' global. Laisser à -1 sauf expert.",
    
    # ================= DISCRIMINATEUR & GAN =================
    "net_d_type": (
        "Architecture du Juge (Discriminateur).\n\n"
        "--- NeoSR ---\n"
        "* UNet : Standard, équilibré.\n"
        "* PatchGAN : Focalisé sur la texture fine locale.\n"
        "* MetaGAN : Très puissant, lourd (beaucoup de VRAM).\n"
        "* EA2-FPN : Avancé, bonne détection des bords/structures. Patch HR (patch LQ × scale) multiple de 32 obligatoire.\n"
        "* DUNet : UNet dense (skip connections denses).\n\n"
        "--- TraiNNer-Redux ---\n"
        "* DUNet : UNet dense (identique à NeoSR).\n"
        "* UNet-SN : UNet + Spectral Normalization (plus stable).\n"
        "* MetaGAN2 : Version 2 de MetaGAN, très puissant.\n"
        "* PatchGAN-SN : PatchGAN + Spectral Normalization.\n"
        "* MultiPatchGAN-SN : PatchGAN multi-échelle + SN, juge à plusieurs résolutions.\n"
        "* VGG-Style : Discriminateur classique basé sur l'architecture VGG (ESRGAN d'origine).\n"
        "* DocRes-Disc : Simple pile Conv+LeakyReLU (dim/num_blocks/bias réglables), issu de l'arch "
        "DocRes (restauration de document) — utilisable comme discriminateur générique même hors "
        "contexte DocRes.\n\n"
        "* Spectral (DualFormer) : Tourne sur le SPECTRE DE FOURIER de l'image (via FFT par patch), "
        "pas sur l'image brute — même architecture VGG-style que 'VGG-Style' mais appliquée après "
        "transformation spectrale. Porté du papier \"On the Effectiveness of Spectral Discriminators "
        "for Perceptual Quality Improvement\" (ICCV 2023, arxiv.org/abs/2307.12027), repo DualFormer.\n"
        "  [i] Dans le papier, le meilleur résultat vient de faire tourner CE discriminateur EN PLUS "
        "d'un discriminateur spatial classique (ex: VGG-Style) en même temps, avec les deux losses "
        "combinées — PAS à la place d'un discriminateur spatial.\n"
        "  Dans TraiNNer-Redux, activez le deuxième discriminateur (D2) pour combiner "
        "les branches spatiale et spectrale.\n\n"
        "* NeXtSRGAN : Discriminateur \"ConvNeXt-based\" du papier NeXtSRGAN (The Visual Computer, "
        "2024, doi.org/10.1007/s00371-024-03797-2, repo TensorFlow officiel PomKlementieff/NeXtSRGAN). "
        "  ⚠ HONNÊTETÉ ARCHI : le code TF réel (function DiscriminatorVGG128, vérifié directement "
        "dans le repo) est en fait une pile VGG128-style classique (5 étages conv3x3→conv4x4 stride2"
        "→BatchNorm, doublant les canaux) quasi identique à 'VGG-Style' — PAS un vrai ConvNeXt (pas de "
        "stem patchify, pas de conv depthwise, pas de LayerNorm, pas de profondeur variable par étage). "
        "Les deux seules différences : activation GELU (étages 1-4 uniquement) au lieu de LeakyReLU, "
        "et tête GlobalAveragePooling+Linear(1) au lieu de Flatten+2 FC (donc pas de contrainte "
        "128x128 fixe). Port fidèle au code réel, pas au nom du papier.\n\n"
        "* Projected GAN : Discriminateur à backbone PRÉ-ENTRAÎNÉ GELÉ (\"Projected GANs Converge "
        "Faster\", NeurIPS 2021, arxiv.org/pdf/2111.01007, repo officiel autonomousvision/projected-gan). "
        "Au lieu d'apprendre à extraire des features depuis zéro, il extrait des features multi-échelles "
        "via un backbone ImageNet gelé (timm tf_efficientnet_lite0) puis n'entraîne qu'une petite tête "
        "de classification légère par-dessus (+ éventuellement des convs de projection cross-channel/"
        "cross-scale) — convergence nettement plus rapide dans le papier.\n"
        "  [i] Génère AUTOMATIQUEMENT le téléchargement du backbone pré-entraîné (~15-20 Mo) au premier "
        "forward, nécessite une connexion internet la première fois (mis en cache ensuite).\n"
        "  ⚠ HONNÊTETÉ : contrairement à Spectral/NeXtSRGAN, ce n'est PAS une technique spécifique à la "
        "super-résolution — c'est une technique générale de training GAN (papier testé sur synthèse "
        "d'image FFHQ/LSUN/ImageNet, pas sur SR), et son backbone est entraîné pour la classification "
        "ImageNet, pas pour juger des artefacts SR spécifiques. À considérer comme une alternative "
        "généraliste qui converge vite, pas comme un discriminateur ciblé SR.\n\n"
        "⚠ Les types ne sont PAS interchangeables entre moteurs."
    ),
    "gan_loss_weight": "Force du GAN.\n[+] Plus haut : Plus de détails, risque d'artefacts.\n[-] Plus bas : Plus stable, risque d'être trop flou.\nStandard : 0.05",
    "real_label_val": "Valeur cible pour les images réelles (1.0).\nParfois réduit à 0.9 (Label Smoothing) pour stabiliser.",
    "fake_label_val": "Valeur cible pour les images générées (0.0).",
    "gan_type": "Type de Loss Adversariale.\n\n--- NeoSR (gan_opt) ---\n* BCE : Binary Cross-Entropy. Standard, efficace, le plus utilisé.\n* MSE : Mean Squared Error. Plus stable que BCE, moins net.\n* Huber : Hybride L1/MSE. Robuste aux outliers.\n\n--- TraiNNer-Redux (ganloss) ---\n* vanilla : Équivalent à BCE. Standard.\n* LSGAN : Least Squares. Plus stable que vanilla.\n* Hinge : Géométrique. Donne des contours nets. Utilisé par StyleGAN.\n* WGAN : Wasserstein. Très stable (pas de crash), convergence lente.\n\n[!] Les types ne sont PAS interchangeables entre moteurs.",
    "lr_d": "Learning rate du discriminateur.\nRecette actuelle (the database) : 1e-4, comme le générateur, avec un DUnet.\nUn D trop fort fabrique du grain / du bruit : baissez-le, ou activez adaptive_d.",

    # ================= CHARGEMENT =================
    "prefetch_mode": "Préchargement des données.\n* Cuda : Rapide, prend de la VRAM.\n* CPU : Lent, économise la VRAM.",
    "num_worker": "Threads CPU pour préparer les images.\n1080 Ti : Mettre entre 2 et 4.\nTrop haut = Surcharge CPU.",

    # ================= LOSSES (FONCTIONS DE PERTE) =================
    "loss_pixel": "Pixel Loss (L1 / L2 / Huber / CHC).\nLa base de tout training. Force l'image à être mathématiquement proche de la cible pixel par pixel.\n\n--- NeoSR ---\nTypes : L1Loss, MSELoss (L2), HuberLoss, chc (Clipped Huber + Cosine Similarity).\nchc améliore la cohérence des couleurs et réduit le bruit.\n\n--- Redux ---\nTypes : l1loss, mseloss, charbonnierloss (Charbonnier = L1 lissé, recommandé).\n\n[+] Augmenter le poids → image plus fidèle mathématiquement.\n[-] Trop de poids → image floue (perd les textures fines).",
    "loss_percep": "Perceptual Loss (VGG19).\nUtilise un réseau VGG pré-entraîné pour comparer les 'caractéristiques' visuelles.\nCrée la netteté structurelle et les textures réalistes.\n\n--- NeoSR ---\nOptions : criterion (l1/l2/huber/chc), patchloss (Patch Loss pour le focus local), ipk (Image Patch Kernel).\nlayer_weights : conv1_2=0.1, conv3_4=1.0, conv4_4=1.0, conv5_4=1.0.\n\n--- Redux ---\nType : perceptualloss. Inclut Focal Distribution (num_proj_fd) + FP16 variant.\ncriterion : charbonnier (défaut), l1.\n\n[+] Augmenter → textures plus nettes, détails fins.\n[-] Trop de poids → artefacts, hallucinations.\n[!] Consomme +1-2 GB VRAM (charge VGG19).\n\n--- Conseil (Discord, 2026) ---\nEn GAN : 0,01 à 0,02. À 1,0 (avec MS-SSIM 1,0) elle détruit la texture.",
    "loss_percep_anime": "Perceptual Anime Loss (ResNet50).\nLoss perceptuelle spécialisée pour l'animation (port de APISR).\nUtilise ResNet50 entraîné sur des données variées — bien mieux que VGG pour l'anime.\n\nBackbone : ResNet50 (layers intermédiaires spécifiques anime).\ncriterion : l1 (défaut).\n\n[+] Bien supérieure à VGG pour l'anime (couleurs plates, bords nets).\n[+] Moins d'hallucinations texture sur zones uniformes.\n[+] Complémentaire ou alternative à SparK FD.\n[!] TraiNNer-Redux uniquement.",
    "percep_criterion": "Méthode de comparaison pour VGG Perceptual.\n- L1 : Strict, très net. Risque d'artefacts en damier.\n- L2/MSE : Plus doux, moins d'artefacts.\n- Huber : Hybride L1/L2, robuste aux outliers. Recommandé NeoSR.\n- Charbonnier : Comme L1 mais lissé. Recommandé Redux.\n- CHC : Clipped Huber + Cosine Similarity (NeoSR uniquement).",
    "percep_layer": "Couche VGG utilisée pour extraire les features.\n* conv1_2 (0.1) : Très local — bruit, grain, pixels.\n* conv2_2 (0.1) : Textures fines — lignes, bords.\n* conv3_4 (1.0) : Formes moyennes — standard.\n* conv4_4 (1.0) : Textures complexes — recommandé SR.\n* conv5_4 (1.0) : Sémantique/abstrait — recommandé GAN.\n\nPoids plus haut = cette couche influence plus le résultat.",
    "fdl_model": "Modèle pour la FDL (Frequency Distribution Loss).\n- vgg : VGG19, classique, bon pour la structure.\n- dinov2 : Transformer Facebook. Comprend mieux les textures et le sémantique.\n- resnet : ResNet101, alternative.\n- effnet : EfficientNet v1.\n\nnum_proj : nombre de projections (24 par défaut, 256 dans le papier original).\n[+] Plus de projections → meilleure qualité perceptuelle.\n[-] Plus lent (heavy hit sur la performance).",

    "loss_wavelet": "Wavelet Guided Loss (WGSR).\nSépare les hautes et basses fréquences via ondelettes.\nStabilise énormément les GANs en guidant chaque composante séparément.\n\n[!] Meilleur en finetuning (activer après ~40K iters via wavelet_init).\n[!] NeoSR uniquement.",
    "weight_loss_wavelet": "Poids de la Wavelet Loss.",
    "wavelet_init": "Délai d'activation de la Wavelet Loss (itérations).\nEx: 80000 = s'active seulement après 80K iters.\nRecommandé : entraîner au moins 40K avant d'activer.",
    "loss_fdl": "Frequency Distribution Loss (FDL).\nLoss perceptuelle basée sur la distribution fréquentielle.\nBacks : DINOv2, VGG19, ResNet101, EfficientNet.\n\n[+] Excellent pour restaurer le grain et les textures complexes.\n[+] Complémentaire à la Perceptual Loss.\n[-] Lourd en calcul (num_proj=24 vs 256 original).\n[!] NeoSR uniquement.",
    "loss_spark": "SparK Perceptual Loss.\nLoss perceptuelle basée sur les features InceptionNext (MetaNeXt, pré-entraîné).\n\nDeux critères :\n- fd : Fourier Domain sliced Wasserstein (magnitude + phase) — recommandé.\n- charbonnier : Charbonnier sur les feature maps brutes.\n\nLes poids sont téléchargés automatiquement (~200 MB) depuis GitHub si path est vide.\n\n[+] Texture très riche, efficace sur le grain et les détails.\n[+] Complémentaire à L1 ou Charbonnier.\n[!] TraiNNer-Redux uniquement.",
    "thicklines_prob": "ThickLines — épaissit les traits/contours de la LQ (filtre custom Redux).\nSimule un trait plus gras / une perte de finesse des lignes.\n\n[+] Augmenter : le modèle apprend à RAFFINER des lignes épaisses → utile anime / line-art.\n[-] 0 = désactivé.\n[!] TraiNNer-Redux uniquement.",
    "lq_usm": "LQ Unsharp Mask — applique un masque de netteté (USM) sur la LQ avant l'entraînement.\nSimule une source déjà sur-accentuée (halos de bord).\n\n[+] Activer : force le modèle à gérer la sur-netteté des sources réelles.\n[!] Niche — surtout si tes LQ d'origine sont déjà sharpenées. TraiNNer-Redux uniquement.",
    "lq_usm_radius_range": "Plage du rayon (px) du flou interne de l'USM appliqué à la LQ.\nUn rayon est tiré au hasard dans cette plage à chaque image.\n\n[+] Rayon ↑ : halos plus larges.\n[-] Rayon ↓ : effet plus fin.",
    "loss_linedistiller": "LineDistiller Loss ★.\nPerte spécialisée pour préserver et affiner les LIGNES / contours (idéal anime & line-art).\nCompare les contours générés à ceux de la cible via un modèle de détection de lignes.\n\n[+] Augmenter le poids : lignes plus nettes, propres et continues.\n[-] Diminuer / 0 : moins d'attention aux contours.\n[!] TraiNNer-Redux uniquement.",
    "loss_percep_fp16": "Perceptual FP16 Loss ★.\nLoss perceptuelle (VGG) calculée en demi-précision (FP16) pour économiser la VRAM et accélérer.\nMême rôle que la Perceptual classique mais plus légère.\n\n[+] Augmenter : textures plus réalistes, détails fins préservés.\n[-] Diminuer / 0 : moins d'effet perceptuel.\n[+] FP16 = ~2× moins de VRAM que la perceptuelle standard.\n[!] TraiNNer-Redux uniquement.",
    "loss_aesop": "AESOP Loss ★ (perceptuelle orientée structure).\nCompare l'organisation globale (formes, structure) plutôt que les pixels isolés.\n\n[+] Augmenter : meilleure cohérence structurelle, moins de déformations.\n[-] Diminuer / 0 : moins de contrainte de structure.\n[!] TraiNNer-Redux uniquement.",
    "loss_bcedice": "BCE + Dice Loss ★.\nCombinaison Binary Cross-Entropy + Dice, idéale pour zones nettes / masques / line-art binaire.\nDeux poids réglables : bce (pixel à pixel) et dice (chevauchement des régions).\n\n[+] Augmenter : contours et aplats plus francs.\n[-] Diminuer / 0 : effet réduit.\n[!] TraiNNer-Redux uniquement.",
    "spark_max_score": "SparK Clamp (Max Score).\nPlafond appliqué au score brut avant multiplication par le poids.\n\nEn mode fd, certains patches extrêmes (banding sévère, sursharp) génèrent des magnitudes FFT explosives → spike > 500 dans les logs.\nLe clamp borne ces spikes sans désactiver la loss.\n\n→ 50.0 : recommandé (max loggé ≈ 10.0 avec weight=0.2).\n→ 0 ou vide : clamp désactivé.\n→ Plus bas = plus restrictif.",
    "loss_ldl": "LDL Loss (Local Discriminative Learning).\nPénalise les artefacts dans les zones à haute fréquence (détails).\ncriterion : l1, l2, huber. ksize : taille du kernel (7 par défaut).\n\n[+] Préserve les détails fins sans flouter.\n[+] Bon complément à L1.\n[!] Disponible NeoSR et Redux.",
    "loss_consistency": "Consistency Loss.\nForce la cohérence des couleurs et de la luminosité entre sortie et cible.\nUtilise les espaces Oklab et CIE L* + Cosine Similarity.\n\nOptions : blur (lissage), cosim (similarité cosinus), saturation/brightness.\nmatch_lq_colors : matcher les couleurs du LQ au lieu du GT.\n\n[!] NeoSR uniquement.",
    "loss_edge": "Edge Loss — pénalise les erreurs sur les contours.\n\n• NeoSR : EdgeLoss (Gradient-Weighted, GW Loss) — critère l1/l2/huber/chc, option corner.\n• TraiNNer-Redux : SobelEdgeLoss (Sobel X+Y sur luma, MSE sur gradient magnitude) — native dev.\n\n[+] Lignes plus nettes, hautes fréquences mieux préservées.\n[+] Complémentaire à Charbonnier/L1.\n[✅] Compatible NeoSR ET TraiNNer-Redux.",
    "loss_mssim": "MS-SSIM Loss (Multi-Scale SSIM).\nMesure la similarité structurelle à plusieurs échelles.\n\n--- NeoSR ---\nOptions : window_size=11, sigma=1.5, K1=0.01, K2=0.03.\n\n--- Redux ---\nType : mssimloss. Options : channels=3, downsample=false, is_prod=true, color_space=yiq.\nVariante sssiml1 disponible (combine SSIM + L1).\n\n[+] Meilleur que L1 pour la structure perçue.\n[-] Peut lisser légèrement les détails très fins.\n\n--- Conseil (Discord, 2026) ---\nPas pendant le pretrain L1 / Charbonnier (étape 1). Ensuite ~0,5 (recette the database).",
    "loss_dists": "DISTS Loss.\nMesure la distance texture/structure via VGG16.\n\n[+] Excellente tolérance aux textures (grain, herbe) contrairement à LPIPS.\n[+] Peut être utilisé seul comme perceptual loss.\n[-] Consomme de la VRAM (+VGG16).\n[!] Disponible NeoSR (dists_loss) et Redux (distsloss).",
    "loss_msswd": "Multiscale Sliced Wasserstein Distance.\nLoss de cohérence couleur basée sur la distance de Wasserstein.\nnum_scale=3, num_proj=24 (128 dans le papier).\n\n[+] Idéal pour les textures aléatoires (herbe, eau, asphalte).\n[+] Complémentaire à Consistency Loss.\n[-] Lourd en calcul.\n[!] NeoSR uniquement.",
    "loss_ff": "Focal Frequency Loss (FFL).\nForce le réseau à générer les fréquences manquantes dans le spectre.\nalpha=1.0, patch_factor=1, ave_spectrum=true.\n\n[+] Récupère les hautes fréquences (détails durs).\n[-] Peut causer des instabilités sans pretrain.\n[!] Disponible NeoSR (ff_loss) et Redux (ffloss).",
    "loss_ncc": "NCC Loss (Normalized Cross-Correlation).\nMesure la corrélation normalisée entre sortie et cible.\n\n[+] Robuste aux changements de contraste/luminosité.\n[!] NeoSR uniquement.",
    "loss_kl": "KL Loss (Kullback-Leibler Divergence).\nMesure la divergence statistique entre distributions.\n\n[!] Activer UNIQUEMENT avec un pretrain. Depuis zéro → NaN/résultats incorrects.\n[!] NeoSR uniquement.",
    "loss_gan": "GAN Loss.\nLe discriminateur force le générateur à produire des images réalistes.\n\n--- NeoSR ---\nTypes : bce (défaut), mse, huber.\n\n--- Redux ---\nType : ganloss. gan_type : vanilla (défaut).\nmultiscaleganloss : multi-échelle pour de meilleurs détails.\n\n[+] Textures nettes et réalistes.\n[-] +30% VRAM, training instable, risque d'artefacts.\nPoids recommandé : 0.1–0.3.",

    # Redux-specific losses
    "loss_hsluv": "HSLuv Loss (Redux uniquement).\nMesure la différence de couleur en espace HSLuv (perceptuellement uniforme).\nhue_weight=0.33, saturation_weight=0.33, lightness_weight=0.33.\n\n[+] Meilleure reproduction des couleurs que L1/L2.\n[+] Poids séparés pour teinte/saturation/luminosité.",
    "loss_cosim": "Cosine Similarity Loss (Redux uniquement).\nMesure l'angle entre vecteurs de pixels.\ncosim_lambda=5.\n\n[+] Bon pour la cohérence couleur globale.",
    "loss_color": "Color Loss (Redux uniquement).\nPénalise les décalages de couleur entre sortie et cible.\ncriterion : l1.\n\n[+] Empêche les dérives chromatiques.",
    "loss_gv": "Gradient Variance Loss (Redux uniquement).\nEncourage des gradients lisses dans l'image.\npatch_size=16, criterion=charbonnier.\n\n[+] Réduit les artefacts de bord.\n[+] Bon complément à Perceptual Loss.",
    "loss_contextual": "Contextual Loss (Redux uniquement).\nCompare les patches locaux via VGG19.\ndistance_type=cosine, band_width=0.5.\n\n[+] Tolère les petits décalages spatiaux.\n[-] Très lourd en calcul.",
    "loss_luma": "Luma Loss (Redux uniquement).\nPénalise les erreurs de luminance uniquement.\ncriterion : l1.\n\n[+] Utile si les couleurs sont bonnes mais la luminosité dévie.",

    # ================= METRICS =================
    "metric_psnr": "Peak Signal-to-Noise Ratio.\nMesure mathématique de la fidélité pixel par pixel.\n[+] Standard universel, rapide à calculer.\n[-] Ne voit pas le flou (une image floue peut avoir un bon PSNR).\n[-] Ne corrèle pas toujours avec la qualité perçue.",
    "metric_ssim": "Structural Similarity.\n[+] Mesure la structure, le contraste et la luminance.\n[+] Plus proche de la perception humaine que le PSNR.\n[-] Reste limité pour les textures fines.",
    "metric_dists": "DISTS Metric.\n[+] Mesure la qualité texture (grain, détails, réalisme).\n[+] Plus proche du jugement humain que PSNR/SSIM.\n[-] Plus lent à calculer.",
    "metric_lpips": "LPIPS (Perceptual).\nMesure la distance visuelle (Plus bas = Mieux). <0.10 est excellent.",
    "metric_niqe": "NIQE (Naturalness).\nScore 'No-Reference'. Évalue si l'image fait 'naturelle' sans la comparer.",

    # ================= DEGRADATIONS (OTF) =================
    "deg_level": "Profil de dégradation (Preset).\nSélectionner un niveau ajustera automatiquement les sliders ci-dessous.\n- Light : Nettoyage léger.\n- Medium : Standard.\n- Heavy : Restauration extrême.",
    "deg_shuffle_prob": "Probabilité de mélanger l'ordre des dégradations (Blur/Resize/Noise).\nPermet de couvrir plus de cas réels.",
    "final_sinc_prob": "Filtre Sinc (Ringing/Gibbs).\nSimule les échos autour des lignes (typique des vieux animes/DVD).\n[+] Indispensable pour nettoyer les vieux encodages.",
    
    # --- STAGE 1 ---
    "resize_prob": "Probabilités [Up, Down, Keep].\nEx: [0.2, 0.7, 0.1] = 20% Upscale, 70% Downscale, 10% Taille originale.",
    "resize_range": "Plage de redimensionnement [Min, Max].\nEx: [0.3, 1.5] = L'image peut être réduite à 30% ou agrandie à 150%.",
    "gaussian_noise_prob": "Probabilité d'appliquer un bruit Gaussien (Grain standard).",
    "noise_range": "Intensité du bruit [Min, Max] (Sigma).\nEx: [0, 15] = De propre à très bruité.",
    "poisson_scale_range": "Bruit de Poisson (Shot Noise).\nSimule le bruit des capteurs numériques (dépend de la luminosité).",
    "gray_noise_prob": "Probabilité que le bruit soit en noir & blanc (au lieu de couleur RGB).",
    "blur_prob": "Probabilité d'appliquer du flou.",
    "blur_kernel_size": "Taille physique du noyau de flou (Impair).\n[+] Grand (21) : Flou très large/doux.\n[-] Petit (7) : Flou léger/net.",
    "blur_sigma": "Écart-type du flou [Min, Max].\nContrôle l'intensité réelle du flou.",
    "kernel_list": "Types de flous possibles (Iso, Aniso, Plateau...).\nPlus la liste est longue, plus le modèle généralise.",
    "kernel_prob": "Probabilités associées à la liste ci-dessus.",
    "betag_range": "Forme du flou (Generalized Gaussian).\nContrôle si le flou est pointu ou plat.",
    "betap_range": "Forme du flou (Plateau).\nContrôle la largeur du plateau central du noyau.",
    "sinc_prob": "Probabilité d'appliquer un noyau Sinc (Ringing) dans l'étape de flou.",

    # --- STAGE 2 ---
    "second_blur_prob": "Probabilité d'activer la 2ème étape de dégradation.\nSimule une image déjà compressée qui est réencodée.",
    "resize_prob2": "Probabilités Resize (Passe 2).",
    "resize_range2": "Plage Resize (Passe 2).",
    "blur_kernel_size2": "Taille Noyau Flou (Passe 2).",
    "blur_sigma2": "Intensité Flou (Passe 2).",
    "compression_prob2": "Probabilité Compression (Passe 2).",
    "gaussian_noise_prob2": "Probabilité Bruit (Passe 2).",
    "noise_range2": "Intensité Bruit (Passe 2).",
    "poisson_scale_range2": "Bruit Poisson (Passe 2).",
    "gray_noise_prob2": "Bruit Gris (Passe 2).",
    "sinc_prob2": "Probabilité Sinc (Passe 2).",
    "betag_range2": "Beta G (Passe 2).",
    "betap_range2": "Beta P (Passe 2).",

    # --- COMPRESSION STAGE 1 ---
    "compression_prob": "Probabilité d'appliquer une compression (JPEG ou WebP) à la passe 1.\n[+] Simule la dégradation par compression de flux vidéo.",
    "compression_range": "Plage de qualité de compression [Min, Max].\nEx: [30, 95]. 30 = très compressé (blocs), 95 = propre.",

    # --- FINAL ---
    "jpeg_prob": "Probabilité d'appliquer une compression JPEG finale.",
    "jpeg_range": "Plage de qualité JPEG [Min, Max].\nGardez le minimum ≥ 40 : en dessous (ex. 20-30), les blocs sont si marqués que le modèle apprend à effacer le détail (« anti-détail »).\nEx. : [40, 95].",
    "jpeg_prob2": "Probabilité d'appliquer un second passage JPEG (Stage 2, après le dernier resize) — simule un ré-encodage successif. À 1.0, s'applique à CHAQUE image d'entraînement : peut détruire les détails fins répétitifs (grain, fils fins) si trop haut.",
    "jpeg_range2": "Plage pour le double JPEG (Simulation d'enregistrements successifs).",
    "sinc_prob": "Probabilité qu'un noyau flou de type sinc (ringing) remplace un noyau iso/aniso/plateau classique (Stage 1). Différent du Sinc final (ringing global de fin de chaîne).",
    "sinc_prob2": "Idem sinc_prob mais pour le Stage 2.",
    "betag_range": "Plage de forme (bêta) des noyaux flou 'generalized' (Stage 1). Contrôle à quel point le noyau s'écarte d'une gaussienne classique.",
    "betap_range": "Plage de forme (bêta) des noyaux flou 'plateau' (Stage 1).",
    "betag_range2": "Idem betag_range mais pour le Stage 2.",
    "betap_range2": "Idem betap_range mais pour le Stage 2.",

    # --- QUANTIFICATION / BANDING (OTF Custom) ---
    "banding_prob": "Probabilité d'appliquer un effet de banding (gradients quantifiés).\n\nLe banding simule les sources anciennes (DVD, vieux encodages, screencaps).\nEn mode OTF, est injecté après les dégradations principales.\n\n[+] Améliore la robustesse aux sources avec bandes de couleur.\n[+] Indispensable pour les datasets anime / vidéo ancienne.\n[-] Ralentit légèrement le chargement des données.",
    "banding_levels_range": "Plage du nombre de niveaux de quantification pour le banding [Min, Max].\nEx: [16, 64].\n- Faible (8-16) : Banding très visible, comme les vieux GIF.\n- Moyen (32-64) : Banding subtil, typique d'un encodage H.264 ancien.\n- Haut (128+) : Effet très léger, presque imperceptible.",
    "smooth_banding_prob": "Probabilité d'appliquer un banding de type encodeur, limité aux zones lisses (dégradés, ciels, ombrages).\nSeule la luminance est quantifiée et uniquement là où l'image est plate : les lignes et textures ne sont pas touchées.\n[+] Apprend au modèle à lisser les marches de dégradé (deband) sans adoucir les lignes. Recommandé : 0.2-0.35.",
    "smooth_banding_levels_range": "Nombre de niveaux de luminance [Min, Max] pour le banding des zones lisses.\n- 48 : marches de ~5 niveaux 8 bits (banding visible).\n- 128 : marches de ~2 niveaux (banding subtil, typique Blu-ray/web).",
    "smooth_banding_dark_prob": "Part des tirages quantifiés en lumière linéaire : les marches deviennent plus grandes dans les tons sombres,\ncomme le banding des dégradés sombres des encodes Blu-ray/web. 0.5 = moitié des cas.",
    "posterize_prob": "Probabilité d'appliquer un effet de posterisation (réduction des niveaux par canal).\n\nLa posterisation est plus agressive que le banding — réduit les niveaux dans chaque canal R/G/B indépendamment.\n\n[+] Simule des sources avec une profondeur de couleur réduite.\n[+] Complémentaire au banding pour couvrir plus de défauts réels.\n[-] Peut créer des artefacts visuels forts si les bits sont trop bas.",
    "posterize_bits_range": "Plage du nombre de bits pour la posterisation [Min, Max].\nEx: [3, 6].\n- 2-3 bits : Poster 'cartoon' très visible (4-8 couleurs par canal).\n- 4-5 bits : Dégradation modérée, simule les encodages lossy.\n- 6-7 bits : Effet très subtil.",

    # --- OPTIQUE / ANALOGIQUE (OTF Custom) ---
    "chroma_prob": "Probabilité d'appliquer un sous-échantillonnage chromatique 4:2:0.\n\nSimule la compression vidéo YCbCr (JPEG, MPEG, DVD). Les contours colorés sont floutés horizontalement et verticalement.\n\n[+] Très réaliste pour les sources vidéo/screencaps.\n[+] Rapide — aucun paramètre à régler.\n[-] Aucun effet sur les images en niveaux de gris.",
    "ca_prob": "Probabilité d'appliquer une aberration chromatique.\n\nDécale les canaux R et B dans des directions opposées (horizontal), simulant un objectif de mauvaise qualité ou une ancienne caméra.\n\n[+] Ajoute un défaut optique réaliste.\n[+] Complémentaire à d'autres dégradations pour données CRT/VHS.\n[-] Peut créer des franges colorées visibles à fort décalage.",
    "ca_shift_range": "Plage du décalage en pixels pour l'aberration chromatique [Min, Max].\nEx: [1, 5].\n- 1-2 px : Effet subtil, quasi-imperceptible.\n- 3-5 px : Frange de couleur visible sur les bords.\n- 6+ px : Effet fort, type vieux scanner ou mauvaise optique.",
    "halation_prob": "Probabilité d'appliquer un effet de halation de film.\n\nLes zones très lumineuses 'saignent' une lueur chaude dans les pixels voisins, comme sur les pellicules argentiques ou les CRT.\n\n[+] Essentiel pour les datasets ciné/anime old-school.\n[+] Donne un caractère organique à l'image.\n[-] Peut saturer les hautes lumières si strength est trop fort.",
    "halation_strength_range": "Plage de l'intensité de la halation [Min, Max].\nEx: [0.05, 0.3].\n- 0.05-0.1 : Lueur très subtile, réaliste film.\n- 0.15-0.3 : Bloom visible, typique super-8 ou bobine ancienne.\n- 0.5+ : Effet stylisé, non réaliste.",
    "salt_pepper_prob": "Probabilité d'appliquer du bruit sel & poivre.\n\nPixels aléatoires blanc (sel) ou noir (poivre), typiques des capteurs analogiques dégradés, CCD anciens, ou transmissions corrompues.\n\n[+] Simule les vieux scanners et appareils photo numériques basiques.\n[+] Très différent du bruit gaussien — entraîne le modèle à ignorer les pixels isolés.\n[-] Visuellement intrusif si amount est trop élevé.",
    "salt_pepper_amount_range": "Plage de la proportion de pixels affectés [Min, Max].\nEx: [0.001, 0.05].\n- 0.001-0.005 : Bruit très discret (1 pixel sur 200-1000).\n- 0.01-0.03 : Bruit modéré, visible mais réaliste.\n- 0.05+ : Bruit fort, images très dégradées.",
    "vhs_prob": "Probabilité d'appliquer des artefacts VHS/analogiques.\n\nCombine : saignement chromatique (canal G/B décalés), dropouts de lignes horizontales simulant des têtes de lecture défaillantes.\n\n[+] Indispensable pour les datasets d'enregistrements VHS, cassettes, captures TV ancienne.\n[+] Couvre plusieurs défauts réels en un seul effet.\n[-] Peut interagir avec chroma_subsampling — les deux ensemble = effet très fort.",
    "vhs_strength_range": "Plage de l'intensité des artefacts VHS [Min, Max].\nEx: [0.1, 0.5].\n- 0.1-0.2 : Saignement léger, lignes rares.\n- 0.3-0.5 : Effets VHS clairement visibles.\n- 0.7+ : Cassette très endommagée, non réaliste.",
    "aliasing_prob": "Probabilité d'appliquer de l'aliasing sur les lignes.\n\nDownscale + upscale nearest-neighbor crée des artefacts en escalier (staircase) sur les bords diagonaux et les lignes fines — typique d'une résolution insuffisante ou d'un resize brutal.\n\n[+] Entraîne le modèle à restaurer les bords nets à partir d'artefacts scalaires.\n[+] Utile pour les sources basse résolution re-upscalées brutalement (pixel art, scans anciens, screenshots).\n[-] À forte probabilité peut masquer les structures de l'image.",
    "aliasing_scale_range": "Plage du facteur d'échelle pour l'aliasing [Min, Max].\nEx: [0.5, 0.85].\n- 0.85-0.95 : Aliasing subtil, bords légèrement pixelisés.\n- 0.65-0.80 : Artefacts escalier visibles sur les diagonales.\n- 0.5-0.6 : Aliasing fort, pixelisation marquée.",
    "interlace_weave_prob": "Probabilité d'appliquer l'entrelacement Weave.\n\nRemplace les lignes impaires par celles d'un champ décalé verticalement → crée des 'dents de peigne' sur les bords diagonaux. Artefact le plus identifiable de la vidéo entrelacée (VHS, MPEG-2 SD, DVD non-désentrelacé).\n\n[+] Indispensable pour les datasets issus de captures TV, VHS, ou DVD entrelacés.\n[+] Artefact très reconnaissable — entraîne efficacement le modèle.",
    "interlace_weave_strength_range": "Intensité de l'effet weave [Min, Max].\n1.0 = entrelacement complet, 0.5 = mélange 50/50.",
    "interlace_flicker_prob": "Probabilité d'appliquer le flicker de champ.\n\nAlterne lignes paires plus claires et lignes impaires plus sombres, simulant la variation de luminosité 50/60 Hz des téléviseurs CRT entrelacés.\n\n[+] Subtil mais réaliste — améliore la robustesse sur les sources TV PAL/NTSC.",
    "interlace_flicker_strength_range": "Intensité du flicker [Min, Max].\nEx: [0.1, 0.4]. 0.4 = ligne paire +40%, ligne impaire -40%.",
    "interlace_blend_prob": "Probabilité d'appliquer le field blending.\n\nMélange l'image avec une version décalée verticalement, simulant le ghosting entre deux champs interlacés ou un désentrelacement par moyennage (bob filter).\n\n[+] Simule le flou de mouvement typique des désentrelaceurs bas de gamme.",
    "interlace_blend_strength_range": "Intensité du blending [Min, Max].\n1.0 = mélange maximum (fantôme fort), 0.3 = léger ghosting.",
    "film_grain_prob": "Probabilité d'appliquer du grain cinéma.\n\nGrain luminance-dépendant (fort dans les tons moyens, faible dans les ombres noires et les hautes lumières) — reproduit le comportement réel de l'argentique. Peut utiliser un grain grossier (size > 1) pour les films 8mm ou 16mm.\n\n[+] Très différent du bruit gaussien — entraîne le modèle à distinguer grain et signal.",
    "film_grain_strength_range": "Intensité du grain cinéma [Min, Max].\nEx: [0.03, 0.12]. 0.12 = grain de film 16mm visible.",
    "film_grain_size_range": "Taille des grains en pixels [Min, Max].\nEx: [1, 2].\n- 1 : Grain fin (35mm, numérique).\n- 2-3 : Grain moyen (16mm).\n- 4+ : Grain très grossier (Super-8, télécine).",
    "oversharp_prob": "Probabilité d'appliquer de la sur-netteté (halos USM).\n\nSimule les halos de bord générés par un filtre Unsharp Mask trop agressif — artefact omniprésent dans les appareils photo grand public, les chaînes de compression vidéo, et les upscalers basiques.\n\n[+] Très utile pour les datasets issus de caméras consommateurs ou de vidéos YouTube re-encodées.\n[+] Force le modèle à reconnaître les halos comme des artefacts, non comme un signal.",
    "oversharp_strength_range": "Intensité des halos de sur-netteté [Min, Max].\nEx: [0.5, 2.0]. 2.0 = halos très visibles (caméra bas de gamme).",
    "scanlines_prob": "Probabilité d'appliquer des scanlines CRT.\n\nAssombrit une ligne sur N, simulant les lignes noires entre les rangées de phosphore d'un écran CRT. Artefact classique des captures de jeux retro, émulateurs, ou télévisions tubes.\n\n[+] Utile pour les datasets de jeux retro ou contenu CRT scanné.",
    "scanlines_strength_range": "Intensité de l'assombrissement des scanlines [Min, Max].\nEx: [0.2, 0.5]. 0.5 = ligne assombrie de 50%.",
    "scanlines_spacing_range": "Espacement entre les scanlines sombres en lignes [Min, Max].\nEx: [2, 4].\n- 2 : Une ligne sombre sur 2 (effet très prononcé).\n- 4 : Une ligne sombre sur 4 (subtil).",

    # ── Custom 3 : Screentone / Dithering / Pixelate / Sinusoïdal / Subsampling ──
    "screentone_prob": "Probabilité d'appliquer un motif screentone halftone.\nSimule la trame de points des impressions manga ou des comics.\n[+] Essentiel pour les datasets manga/scan numérique.\n[-] Ralentit légèrement (calcul de grille rotée).",
    "screentone_dot_size": "Taille des cellules de la trame [Min, Max] en pixels.\nEx: [7, 15]. Petit = trame fine (impression haut-res). Grand = trame visible (vieux scan).",
    "screentone_angle": "Angle de rotation de la trame en degrés [Min, Max].\nEx: [0, 90]. Varie pour éviter un moiré uniforme.",
    "screentone_dot_type": "Forme des points du motif screentone.\ncircle : Standard manga.\nsquare : Impression digitale.\ncross : Effet gravure/BD western.",
    "screentone_color_space": "Espace couleur dans lequel le motif est appliqué.\nrgb : Tous les canaux. gray : Luminance uniquement (plus réaliste).",
    "dithering_prob": "Probabilité d'appliquer un tramage de couleurs.\nSimule la réduction de palette (vieux jeux, GIF, palettes 8-bit).\n[+] Utile pour datasets de captures de jeux retro ou exports GIF/PNG 8-bit.",
    "dithering_color_ch": "Nombre de couleurs pour le tramage [Min, Max].\nEx: [2, 8]. 2 = Noir et blanc, 8 = Palette réduite.",
    "dithering_type": "Algorithme de tramage.\nfloyd_steinberg : Diffusion d'erreur classique — recommandé.\nordered : Tramage Bayer (motif régulier).\nquantize : Réduction simple sans diffusion.\natkinson : Tramage léger (Apple Mac originel).",
    "dct_block_prob": "Probabilité d'appliquer une dégradation par blocs DCT façon codec vidéo (inspiré ArtCNN v1.6.2, notre implémentation — pas un port officiel, technique non publiée).\nDCT 4×4 (comme AVC/HEVC/AV1, pas le 8×8 de JPEG) + table de quantization radiale (dépend uniquement de la distance à la fréquence DC, pas du JPEG standard).\n[+] Artefacts de blocs plus fins et plus \"génériques codec\" que le JPEG classique déjà présent ailleurs — complémentaire, pas un remplacement.",
    "dct_block_quality_range": "Qualité façon JPEG [Min, Max], 1-100.\nBas = quantization forte (blocs visibles, perte de détail). Haut = quasi-transparent.\nEx: [20, 80] pour un bon éventail d'intensités.",
    "dct_block_size_range": "Taille du bloc de transformée [Min, Max].\n4 = façon AVC/HEVC (recommandé, fidèle à la description ArtCNN). 8 = façon JPEG classique.",
    "dct_block_chroma_scale_range": "Facteur de quantization supplémentaire pour Cb/Cr (chroma) vs Y (luma) [Min, Max].\n1.0 = même quantization que la luma. 2.0 = chroma 2× plus grossière (convention codec standard, l'œil est moins sensible à la chroma).",
    "dct_block_yuv": "Matrice de conversion RGB→YCbCr utilisée avant la transformée DCT.\n601 = SD/DVD. 709 = HD standard. 2020 = 4K/HDR.",
    "pixelate_prob": "Probabilité d'appliquer une pixelisation.\nSous-échantillonnage nearest-neighbor → ↓ puis ↑ → blocs visibles.\n[+] Simule les assets basse résolution, jeux retro, images web compressées.",
    "pixelate_size": "Taille des blocs de pixelisation [Min, Max] en pixels.\nEx: [2, 16]. 2 = léger flou par blocs. 16 = gros pixels '8-bit'.",
    "sin_prob": "Probabilité d'appliquer une ondulation sinusoïdale de luminosité.\nSimule les artefacts de compression vidéo ou les interférences analogiques.\n[+] Utile pour les datasets vidéo compressée ou les captures TV.",
    "sin_shape": "Période de l'ondulation en pixels [Min, Max].\nEx: [100, 600]. Petit = ondulations serrées. Grand = dérive lente.",
    "sin_alpha": "Amplitude de l'ondulation [Min, Max] (fraction de 255).\nEx: [0.1, 0.4]. 0.1 = subtil. 0.4 = clairement visible.",
    "sin_bias": "Déphasage de l'onde via bruit aléatoire [Min, Max] × π.\nEx: [0.8, 1.2]. Varie la position de départ de l'onde.",
    "sin_orientation": "Direction des ondulations.\nhorizontal : Bandes verticales (lignes de scan).\nvertical : Bandes horizontales.\naléatoire : Choix aléatoire par image.",
    "subsampling_prob": "Probabilité d'appliquer un sous-échantillonnage chroma configurable (wtp-style).\nVersion avancée du chroma subsampling avec matrice YUV et format personnalisables.\n[+] Plus précis que le chroma_prob standard pour certains encodages vidéo.",
    "subsampling_format": "Format de sous-échantillonnage chroma.\n4:4:4 : Aucune réduction. 4:2:2 : Horizontal ×2. 4:2:0 : ×2 H et V (standard JPEG). 4:1:1 : Forte réduction H.",
    "subsampling_yuv": "Matrice de conversion YUV.\n601 = SD/vidéo ancienne. 709 = HD. 2020 = UHD.",

    # ── Custom 4 : Niveaux couleur / Saturation / Shift / Halo ──────────────────
    "color_level_prob": "Probabilité d'appliquer un ajustement de niveaux de couleur.\nSimule les images trop sombres, trop claires, ou avec plage dynamique compressée.\n[+] Robustesse aux sources avec histogramme non optimal.",
    "color_level_high": "Niveau de sortie maximum [Min, Max] (0–255).\nEx: [220, 255]. 220 = image légèrement délavée (saturation compressée).",
    "color_level_low": "Niveau de sortie minimum [Min, Max] (0–255).\nEx: [0, 35]. 35 = voile gris (source bon marché ou vieilli).",
    "color_level_gamma": "Correction gamma [Min, Max].\nEx: [0.7, 1.5]. < 1.0 = image sombre. > 1.0 = image plus claire.",
    "wtp_halo_prob": "Probabilité d'appliquer des halos de ringing (wtp-style).\nAmplifie les hautes fréquences aux bords — sur-netteté agressive commune aux caméras bas de gamme et à la compression JPEG forte.\n[+] Crucial pour datasets de captures d'écran ou vidéo sur-sharpée.",
    "wtp_halo_strength": "Intensité du halo/ringing [Min, Max].\nEx: [0.1, 0.5]. 0.5 = halos clairement visibles autour des bords.",
    "wtp_halo_radius": "Rayon du noyau de flou utilisé pour générer les halos [Min, Max] en pixels.\nEx: [3, 12]. Grand rayon = halos plus larges (sur-netteté globale).",
    "saturation_prob": "Probabilité d'appliquer un ajustement de saturation.\nSimule les images sur-saturées (réglage TV agressif) ou désaturées (vieux scan).\n[+] Améliore la robustesse aux sources avec saturation non neutre.",
    "saturation_range": "Plage du facteur de saturation [Min, Max].\nEx: [0.3, 1.8]. < 1.0 = désaturation (grisé). > 1.0 = sur-saturation (couleurs criardes). 1.0 = neutre.",
    "shift_prob": "Probabilité d'appliquer un décalage de pixels (glitch).\nDécale tous les pixels d'un axe — simule les erreurs de compression ou artefacts CCD.\n[+] Utile pour les datasets de captures glitchées ou vieux encodages.",
    "shift_range": "Amplitude du décalage en pixels [Min, Max].\nEx: [1, 8]. Petit = glitch subtil. Grand = décalage visible.",
    "shift_axis": "Axe du décalage pixel.\nhorizontal : Glitch latéral (artefact scan-line).\nvertical : Glitch vertical.\nles deux / both : Combiné.",

    # ── NEW : DiscBlur / Vignette / QuantizeDepth / Clusters Couplés ────────────
    "disc_blur_prob": "Probabilité d'appliquer un flou bokeh/défocus (disc blur).\nApproche d'un noyau disque — simule une mise au point ratée ou une optique cheap.\n[+] Réaliste pour les datasets de photos prises hors focus.\n[+] Différent du flou gaussien : bords moins lissés, plus 'photographique'.",
    "disc_blur_radius_range": "Rayon du flou défocus [Min, Max] en pixels.\nEx: [2, 8]. 2 = léger défocus. 8 = fort hors-focus.",
    "vignette_prob": "Probabilité d'appliquer un vignettage de lentille.\nAssombrit progressivement les bords de l'image — artefact très commun sur les optiques bas de gamme et les anciennes pellicules.\n[+] Très réaliste pour les photos issues de smartphones, objectifs cheap ou pellicules.",
    "vignette_strength_range": "Intensité du vignettage [Min, Max].\nEx: [0.2, 0.6]. 0.6 = coins très sombres (objectif old/cheap).",
    "vignette_radius_range": "Rayon de la zone nette [Min, Max] (fraction de la diagonale).\nEx: [0.45, 0.75]. 0.45 = vignette commence dès le milieu. 0.75 = seulement les coins.",
    "quantize_depth_prob": "Probabilité d'appliquer une réduction de profondeur bit uniforme.\nContrairement au posterize (arrondi par canal), quantize découpe l'espace en niveaux égaux — simule les captures 6-bit ou 5-bit (vieux écrans, caméras bas de gamme).\n[+] Différent du banding : pas d'artefact de palette, mais une quantification uniforme.",
    "quantize_depth_bits_range": "Profondeur bit cible [Min, Max] bits par canal.\nEx: [4, 7]. 4 bits = 16 niveaux par canal (effet fort). 7 bits = 128 niveaux (subtil).",
    "coupled_optical_prob": "Probabilité d'appliquer le cluster 'Optique Cheap' (couplé).\nDisc Blur + Vignette + Aberration Chromatique tirent ENSEMBLE sur un seul roll probabiliste.\nConcepte sr_degrade : les défauts d'une optique bas de gamme co-occurrent toujours — plus réaliste que des prob. indépendantes.\n[+] Simule un vrai objectif cheap/vieux. [!] Désactiver les 3 dégradations individuelles pour éviter le double-effet.",
    "coupled_vintage_prob": "Probabilité d'appliquer le cluster 'Vintage' (couplé).\nVHS + Banding + Film Grain tirent ENSEMBLE.\nConcepte sr_degrade : sur une vraie cassette VHS, ces 3 artefacts sont inséparables.\n[+] Très réaliste pour les datasets de captures VHS/analogiques. [!] Idem — désactiver les 3 individuellement.",

    # ================= PARAMÈTRES ARCHITECTURES =================
    # --- COMMUNS ---
    "window_size": "Fenêtre d'attention (Transformer).\n[+] 16/32 : Voit plus large, mieux pour les motifs répétés.\n[-] 8 : Moins de VRAM, calcul plus rapide.",
    "num_feat": "Nombre de canaux internes (Neurones).\n[+] 64/128 : Modèle plus 'intelligent', plus lent.\n[-] 48 : Modèle 'Light', rapide.",
    "embed_dim": "Dimension de l'embedding (Similaire à num_feat).\nStandard : 180 (Lourd), 60 (Léger).",
    "upscale": "Facteur d'échelle (fixé par votre projet).",
    "upsampling": "Facteur d'échelle (fixé par votre projet).",
    
    # --- OMNISR & SPÉCIFIQUES ---
    # bias, pe, etc. sont gérés en interne pour éviter les doublons
    
    # --- AUTRES ARCHITECTURES ---
    "block_num": "Nombre de blocs d'attention.",
    "flash_attn": "Flash Attention.\n[+] True : Accélération massive.\n[-] False : Compatibilité maximale.",
    "squeeze_factor": "Facteur de compression interne (HAT/DRCT).\nInflue sur la complexité du calcul.",
    "compress_ratio": "Ratio de compression pour l'attention.",
    "split_size": "Découpage de l'attention (DAT/RGT).\nGère comment l'image est divisée pour le traitement.",
    "depth": "Profondeur du réseau (Nombre de couches).\n[+] Plus profond = Meilleure qualité, plus lent.",
    "depths": "Profondeur par étage (Liste).\nEx: [6, 6, 6, 6].",
    "n_blocks": "Nombre de blocs de traitement.",
    "expansion_ratio": "Facteur d'expansion du Feed-Forward Network (FFN).",
    "expansion_factor": "Facteur d'expansion du canal (Similaire à ci-dessus).",
    "use_ea": "Efficient Attention (Optimisation VRAM).",
    "use_dysample": "DySample Upscaling.\nPlus moderne que PixelShuffle, évite l'effet damier.",
    "unshuffle_mod": "PixelUnshuffle.\nRéduit la taille spatiale en augmentant les canaux.",
    "img_size": "Taille d'image interne pour l'entraînement (souvent égal à patch_size).",
    "norm": "Normalisation des couches (True/False).",
    "n_resgroups": "Groupes de résiduels (RCAN).",
    "n_resblocks": "Blocs par groupe (RCAN).",
    "reduction": "Facteur de réduction du canal (RCAN).",
    "qkv_bias": "Biais pour Query/Key/Value (Attention).",
    "drop_rate": "Taux de dropout (Oubli volontaire pour éviter le sur-apprentissage).",
    "attn_drop_rate": "Taux de dropout de l'attention.",
    "drop_path_rate": "Taux de dropout des chemins (Stochastic Depth).",
    "ape": "Absolute Positional Encoding.",
    "patch_norm": "Normalisation des patchs.",
    "mean_norm": "Normalisation par la moyenne.",
    "d8": "Utilisation de D8 (Rotation/Flip interne).",
    "num_heads": "Nombre de têtes d'attention (Multi-Head Attention).",
    "gc": "Growth Channel (DRCT).",
    "conv_scale": "Échelle de convolution.",
    "overlap_ratio": "Ratio de chevauchement des fenêtres.",
    "img_range": "Plage des valeurs de pixels (1.0 ou 255.0).",
    "resi_connection": "Type de connexion résiduelle (1conv, 3conv...).",
    "upsampler": (
        "Méthode d'upscaling pour le générateur :\n\n"
        "• dys / dysample (DySample) — Points d'échantillonnage appris dynamiquement. "
        "Meilleure qualité générale pour SPANPlus/SPAN/GFISRv2/FIGSR. ✅ Recommandé.\n\n"
        "• pixelshuffle — Pixel Shuffle standard avec init ICNR. "
        "Bon équilibre qualité/vitesse.\n\n"
        "• pixelshuffledirect / ps — Pixel Shuffle simplifié sans ICNR. "
        "Plus rapide, qualité légèrement inférieure. Défaut sur la plupart des archi.\n\n"
        "• nearest+conv — Nearest-neighbor + conv. Le plus rapide, pour edge/mobile.\n\n"
        "• conv / lp — Conv simple (pas de vrai upsampling). SPANPlus/ESCRealM uniquement, "
        "scale=1 seulement (restauration/débruitage sans upscale).\n\n"
        "• transpose+conv — Convolution transposée (déconvolution). Apprend directement l'upscaling, "
        "plus lourd que pixelshuffle, peut créer des artefacts en damier (checkerboard).\n\n"
        "• pa_up — Pixel Attention Upsampling : pixelshuffle + attention pixel-wise sur les features "
        "avant l'agrandissement. Un peu plus lent, meilleure netteté sur les détails fins.\n\n"
        "• lda — Location-aware Dynamic Aggregation : agrégation dynamique des features tenant compte "
        "de la position, spécifique à FIGSR. Plus coûteux que dysample mais plus précis sur les lignes/bords."
    ),
    "num_in_ch": "Nombre de canaux d'entrée. 3 = RGB (standard). 1 = niveaux de gris.",
    "num_out_ch": "Nombre de canaux de sortie. Doit correspondre à num_in_ch. Standard : 3.",
    
    # --- DISCRIMINATEURS ---
    "dims": "Dimensions des couches (Liste).\nEx: [48, 96, 192]. Contrôle la taille du réseau.",
    "blocks": "Nombre de blocs par étage (Liste).\nEx: [3, 3, 9, 3].",
    "attention": "Attention dans le Discriminateur (MetaGAN).\n[+] True : Meilleure qualité de texture.\n[-] False : Beaucoup moins de VRAM utilisée.",
    "head_dim": "Dimension de la tête d'attention.",
    "segmentation_channels": "Canaux pour la segmentation (EA2FPN).",
    "pyramid_channels": "Canaux pour la pyramide de features (EA2FPN).",
    "use_sn": "Spectral Normalization.\nStabilisatateur de GAN. Laisser sur True généralement.",
    "use_sigmoid": "Utilise une activation Sigmoid à la sortie (0-1).",
    "skip_connection": "Connexions de saut (Skip Connections) pour UNet.",
    "num_layers": "Nombre de couches (PatchGAN).",
    "act": (
        "Fonction d'activation non-linéaire du réseau :\n\n"
        "• lrelu (Leaky ReLU) — Standard, laisse passer un peu de signal négatif (évite les neurones morts). "
        "Rapide, bon défaut.\n\n"
        "• relu — Coupe tout signal négatif à 0. Plus simple, peut créer des neurones morts.\n\n"
        "• gelu — Activation lisse (utilisée dans les transformers). Légèrement plus lourde, "
        "souvent meilleure convergence sur les archs à attention.\n\n"
        "• silu (Swish) — Lisse comme GELU, un peu moins coûteuse. Bon compromis."
    ),
    "category_size": "Taille de catégorie (ATD).",
    "dw_size": "Taille du noyau Depth-Wise.",
    "num_conv": "Nombre de convolutions (Compact).",
    "act_type": (
        "Type d'activation utilisé dans le bloc de convolutions (ex: Compact/SRVGGNetCompact) :\n\n"
        "• prelu — ReLU paramétrique : la pente négative est apprise pendant l'entraînement. Défaut, "
        "légèrement meilleure qualité que lrelu à coût quasi nul.\n\n"
        "• relu — Coupe tout signal négatif à 0. Le plus simple/rapide.\n\n"
        "• leaky_relu — Pente négative fixe (non apprise), évite les neurones morts sans coût d'apprentissage.\n\n"
        "• gelu — Activation lisse, un peu plus lourde, rarement nécessaire sur ces archs légères."
    ),
    "split_size_0": "Taille de split dimension 0.",
    "split_size_1": "Taille de split dimension 1.",
    "pro": "Mode Pro (CuGAN).",
    "nf": "Nombre de filtres.",
    "num_head": "Nombre de têtes.",
    "ITL_blocks": "Blocs ITL (DITN).",
    "SAL_blocks": "Blocs SAL (DITN).",
    "attn_type": (
        "Implémentation du mécanisme d'attention :\n\n"
        "• sdpa (Scaled Dot-Product Attention) — Attention standard des transformers, "
        "utilise le kernel optimisé PyTorch (rapide, économe en VRAM). Recommandé.\n\n"
        "• linear — Attention linéaire (complexité réduite en séquence longue), "
        "plus légère en VRAM sur de grandes images mais légèrement moins précise."
    ),
    "hidden_rate": "Taux caché.",
    "base_win_size": "Taille de fenêtre de base.",
    "hier_win_ratios": "Ratios de fenêtre hiérarchique.",
    "interval_size": "Intervalle.",
    "n_feats": "Nombre de features.",
    "dilation": "Dilatation.",
    "res_scale": "Echelle résiduelle.",
    "channels": "Canaux.",
    "num_DFEB": "Nombre de blocs DFEB.",
    "im_feat": "Features image.",
    "attn_feat": "Features attention.",
    "kernel_size": "Taille du noyau.",
    "split_ratio": "Ratio de division.",
    "lk_type": (
        "Type de décomposition du grand noyau de convolution (PLKSR) :\n\n"
        "• PLK — Partial Large Kernel : applique le grand noyau sur une partie seulement des canaux. "
        "Bon compromis vitesse/qualité, valeur par défaut.\n\n"
        "• SparsePLK — Variante creuse (sparse) de PLK : encore plus légère en calcul, "
        "légère perte de qualité possible.\n\n"
        "• RectSparsePLK — Version creuse avec noyaux rectangulaires (non carrés) : "
        "capture mieux les structures directionnelles (lignes fines, bords)."
    ),
    "c_ratio": "Ratio C.",
    "embed_dims": "Dimensions d'embedding.",
    "num_stages": "Nombre d'étapes.",
    "mlp_ratios": "Ratio MLP.",
    "num_grow_ch": "Canaux de croissance.",
    "feature_channels": "Nombre de canaux internes du réseau (largeur du modèle).\n\nPlus la valeur est élevée, plus le réseau est large : meilleure capacité de représentation, mais plus lourd en VRAM et plus lent à entraîner.\n\nValeurs courantes par architecture :\n• SPAN / SPANPlus standard : 48–52\n• SPANPlus léger (_s) : 32–48\n• CFSR / FlexNet : 64–96\n• MoESR / MoSRv2 : 48–64\n\n[↑] Augmenter → meilleure qualité, +VRAM\n[↓] Réduire → modèle plus rapide, plus léger",
    "num_modules": "Nombre de modules.",

    # ================= SMoSR =================
    "smosr_dim": "Nombre de canaux features (largeur du réseau).\n[+] Plus élevé → meilleure qualité, +VRAM.\n[-] Plus bas → modèle plus léger et rapide.\nDéfaut : 48 (équilibre légèreté/qualité, comparable à SPAN-S).",
    "heart_depths": "HEART — nombre de blocs dans chaque groupe résiduel (un nombre par groupe).\n[+] Plus de blocs → meilleure qualité, beaucoup plus lent et +VRAM.\nDéfaut : [6, 6, 6, 6, 6, 6] (template officiel). Même nombre d'éléments que Num Heads.",
    "heart_num_heads": "HEART — têtes d'attention par groupe (un nombre par groupe, même longueur que Depths).\nEmbed Dim doit être divisible par chaque valeur.\nDéfaut : [6, 6, 6, 6, 6, 6].",
    "heart_window_size": "HEART — taille des fenêtres d'attention (pixels).\n[+] Plus grande → plus de contexte, +VRAM.\nPatch LQ conseillé : multiple de cette valeur (template : 96 avec 32).\nN'est PAS stocké dans le modèle : gardez 32 pour pouvoir réutiliser le modèle partout.\nDéfaut : 32.",
    "heart_attention_freq": "HEART — une couche d'attention tous les N blocs (les autres blocs sont convolutifs).\n[-] 1 = attention partout → plus lent, +VRAM.\n[+] Plus grand → plus rapide.\nDéfaut : 2.",
    "nerve_dim": "NERVE — nombre de canaux features (largeur du réseau).\n[+] Plus élevé → meilleure qualité, +VRAM.\nDéfaut : 64.",
    "nerve_n_blocks": "NERVE — nombre de blocs résiduels (profondeur).\n[+] Plus de blocs → meilleure qualité, plus lent.\nDéfaut : 24.",
    "ucan_embed_dim": "UCAN combine attention par fenêtres, attention linéaire Hedgehog et convolutions à grand noyau.\nLargeur du réseau en canaux, multiple de 8 avec les têtes par défaut. Défaut 48.",
    "ucan_depth": "Nombre de blocs d’attention hybride par groupe. Défaut 4 pour UCAN et 6 pour le préréglage UCAN-L.",
    "ucan_window": "Côté de la fenêtre d’attention partagée, en pixels LQ. Défaut 16. Le bloc SDPA utilise une fenêtre distincte de 32 pixels.",
    "ucan_conv_depth": "Nombre de blocs de convolution à grand noyau par groupe. Défaut 5.",
    "ucan_mlp_ratio": "Rapport entre la largeur interne des blocs SGFN et la largeur du réseau. Le nombre entier de canaux internes doit être pair. Défaut 1.",
    "ucan_checkpoint": "Recalcule les blocs d’attention au retour arrière pour réduire la VRAM en entraînement, au prix de calculs supplémentaires.",
    "spanv2_width": "SPANV2 de XiaomiMM combine une attention apprise par convolution 1×1 et une branche d’agrandissement proche voisin. Largeur par défaut : 32 pour SPANV2, 48 pour SPANV2-F48.",
    "spanv2_bias": "Active le biais des convolutions du tronc et de la tête. Les poids NTIRE utilisent false.",
    "dwmamba_width": "DWMamba de WMESR sépare les basses fréquences (Mamba) et les hautes fréquences (CNN) par ondelettes de Haar, puis croise les deux branches. La largeur doit être divisible par chaque nombre de têtes.",
    "dwmamba_depths": "Nombre de blocs par groupe, dans le même ordre que les nombres de têtes. Défaut : [2, 2, 2, 2].",
    "dwmamba_heads": "Nombre de têtes d’attention par groupe. Défaut : [4, 4, 4, 4].",
    "dwmamba_state": "Taille de l’état récurrent du scan Mamba. Défaut : 8.",
    "dwmamba_window": "Côté de la fenêtre d’attention en pixels de la sous-bande basse fréquence. Le modèle complète l’entrée LQ au multiple de deux fois cette taille. Défaut : 16.",
    "dwmamba_rank": "Rang de la factorisation du dictionnaire de prompts utilisé par le scan. Défaut : 32.",
    "dwmamba_tokens": "Nombre de prompts appris entre lesquels le routeur choisit pour chaque position. Défaut : 64.",
    "dwmamba_kernel": "Taille impaire du noyau de convolution dans les blocs feed-forward. Défaut : 5.",
    "dwmamba_ratio": "Facteur d’expansion de la largeur interne du scan et des blocs feed-forward. Défaut : 2.",
    "dwmamba_upsampler": "Tête de reconstruction. PixelShuffle direct est le réglage NTIRE. PixelShuffle par étages accepte ×1, ×3 et les puissances de deux. nearest+conv est réservé au ×4 et conv au ×1.",
    "dwmamba_residual": "Nombre de convolutions sur la connexion résiduelle du tronc. Défaut NTIRE : 1conv.",
    "wiresr_dim": "WireSR — largeur du réseau (canaux).\n[+] Plus élevé → meilleure qualité, +VRAM. Le modèle 1x_Wired utilise 96.\nDéfaut : 64.",
    "wiresr_n_blocks": "WireSR — nombre de blocs WireBlock (profondeur). 1x_Wired : 32.\nDéfaut : 24.",
    "wiresr_stripe": "WireSR — longueur des convolutions en bandes horizontales/verticales (lignes longues et fines).\n[+] Plus long → suit mieux les longues lignes, plus lent.\nDéfaut : 61.",
    "wiresr_diag": "WireSR — taille des convolutions diagonales (lignes obliques, crénelage). 1x_Wired : 21.\nDéfaut : 17.",
    "wiresr_attn_every": "WireSR — une attention canal tous les N blocs (0 = jamais). 1x_Wired : 4.\nDéfaut : 5.",
    "fdat_rd_unshuffle": "FDAT-RD — entrée « pixel-unshuffle » pour les scales 1-2 : le réseau travaille sur une image 2× plus petite (beaucoup plus rapide).\nRecette de l'auteur : true en 2x, avec un patch LQ de 120.\nPatch LQ : multiple de 60 avec unshuffle en 2x (sinon de 30), par ex. 60 ou 120, pas 64/96/128. Sinon le modèle laisse une ligne sombre en bas/à droite hors de l'app (chaiNNer, ONNX) sur les tailles multiples de 60 (720×480, 1920×1080).\nDéfaut : true.",
    "fdat_rd_groups": "FDAT-RD — nombre de groupes résiduels.\nPlus = plus de capacité, plus lent.\nSmall/Medium : 4, Large : 6.",
    "fdat_rd_depth": "FDAT-RD — répétitions du motif spatial → canal → dictionnaire par groupe (2 → 6 blocs).\nDéfaut : 2.",
    "fdat_rd_dict": "FDAT-RD — taille du dictionnaire appris de structures (traits, yeux, cheveux) que chaque pixel peut consulter.\nMultiple de 32 conseillé.\nSmall 64, Medium 128, Large 256.",
    "fdat_rd_checkpoint": "FDAT-RD — gradient checkpointing : recalcule au lieu de stocker, pour baisser fortement la VRAM d'entraînement (plus lent).\nUtile pour les grands patchs ou le preset Large. Sans effet à l'inférence.\nDéfaut : false.",
    "fdat_rd3_stem": "FDAT-RD3 (2×) — resize agrandit l’entrée de 2×, puis applique un pixel-unshuffle ×4. Unshuffle applique directement un pixel-unshuffle ×2 et permet le chargement des poids FDAT-RD 2× compatibles. Dans les deux cas, le corps travaille à la moitié de la résolution LQ.\nChoisir un patch LQ multiple de 60 pour éviter le padding. Recettes de l’auteur : 120 en L1, 240 en GAN.",
    "fdat_rd3_resize": "Noyau du redimensionnement fixe dans le mode resize. Les recettes L1 et GAN de l’auteur utilisent Mitchell (bicubique B = C = 1/3).",
    "fdat_rd3_groups": "Nombre de groupes résiduels. Small et Medium en utilisent 4, Large en utilise 6. Chaque groupe suit le même motif de blocs.",
    "fdat_rd3_depth": "Nombre de répétitions du motif spatial → canal → dictionnaire dans chaque groupe. Une valeur de 2 donne 6 blocs par groupe.",
    "fdat_rd3_dict": "Nombre de jetons appris du dictionnaire consulté par chaque pixel. Small : 64, Medium : 128, Large : 256.",
    "fdat_rd3_checkpoint": "Recalcule les blocs pendant la rétropropagation pour réduire la VRAM d’entraînement, au prix de calculs supplémentaires. Désactivé par défaut.",
    "tfdatv2_depth": "TFDAT v2 — blocs par groupe et par type (spatial + canal) : 3 → 6 blocs par groupe.\nPlus = meilleure qualité, plus lent.\nDéfaut : 3 (2x_bndl_animefilm_v3).",
    "tfdatv2_flow": "TFDAT v2 — largeur du réseau de flux optique pyramidal (canaux du 1er niveau ; ×2 et ×3 aux niveaux suivants).\nGère l'alignement des frames voisines sur la frame centrale.\nDéfaut : 32.",
    "motsr_stage": "MoTSR — partie du réseau entraînée.\n• joint : tout le réseau (choix sûr, y compris sans pretrain).\n• bootstrap : seulement la fusion temporelle et les retours récurrents ; le corps image est gelé. À utiliser avec un pretrain MoSRv2 2x (champ Pretrain Model), sinon le corps reste aléatoire.\n• partial : + les N derniers blocs et la tête (voir Blocs dégelés).\nRecette de l'auteur : bootstrap → partial → joint, en reprenant à chaque fois le modèle précédent en pretrain.\nDéfaut : joint.",
    "motsr_unfreeze": "MoTSR — nombre de derniers blocs entraînés en étape « partial ». Ignoré en joint/bootstrap.\nDéfaut : 6.",
    "motsr_dim": "MoTSR — largeur du corps MoSRv2. Doit être identique au pretrain MoSRv2 utilisé.\nDéfaut : 64.",
    "motsr_n_block": "MoTSR — nombre de blocs du corps MoSRv2. Doit être identique au pretrain MoSRv2 utilisé.\nDéfaut : 24.",
    "motsr_temporal_dim": "MoTSR — canaux de la fusion temporelle des 5 frames.\n[+] Plus élevé → plus de capacité temporelle, +VRAM.\nDéfaut : 32.",
    "motsr_feedback_dim": "MoTSR — canaux des 2 branches de retour récurrent (sorties des frames précédentes).\nDéfaut : 32.",
    "smosr_n_mb": "Nombre de Self-Modulation Blocks (SMB) intermédiaires.\nChaque bloc applique une auto-modulation de type SiLU sur les features.\n[+] Plus élevé → meilleure capacité de représentation, légère hausse VRAM.\n[-] Plus bas → modèle plus rapide.\nDéfaut : 3 (recommandé par l'auteur).",
    "smosr_rep": "Reparamétisation des convolutions (Rep).\nEn mode Rep=True : pendant l'entraînement, plusieurs branches sont utilisées et fusionnées en une seule conv standard à l'export.\n[+] Améliore légèrement la qualité sans coût à l'inférence.\n[!] Utiliser le même mode (True/False) tout au long de l'entraînement — ne pas mélanger les checkpoints.",
    "smosr_upsampler_mid_dim": "Dimension intermédiaire du module d'upsample.\nUtilisé uniquement pour certains upsamplers (pixelshuffle, pa_up, dysample).\nPlus élevé = meilleure reconstruction, légèrement plus lourd.\nDéfaut : 32.",

    # ================= SpanC =================
    "spanc_scale_list": "Liste des facteurs d'agrandissement supportés simultanément.\nEx: '(2, 3, 4)' entraîne un seul modèle gérant les 3 scales.\n[!] Inclure tous les scales voulus à la création — non modifiable après sur un checkpoint existant.\nDéfaut : (2, 4).",
    "spanc_eval_base_scale": "Scale de base utilisé pour l'inférence.\nDoit être inclus dans scale_list.\nLa sortie est toujours calculée relativement à ce scale.\nDéfaut : 2.",
    "spanc_implicit_dim": "Dimension du réseau implicite IGConv (Implicit Grid Convolution).\nContrôle la capacité du module d'upscale adaptatif multi-scale.\n[+] Plus élevé → meilleure interpolation des kernels.\n[-] Plus élevé → +VRAM, +temps.\nDéfaut : 256.",
    "spanc_latent_layers": "Nombre de couches du réseau latent dans IGConv.\nPlus élevé = meilleure interpolation des noyaux multi-scale.\nDéfaut : 4.",

    # ================= CATANet =================
    "catanet_dim": "Dimension des features (largeur du réseau).\nPlus élevé → meilleure qualité, +VRAM.\nDéfaut : 40.",
    "catanet_block_num": "Nombre de blocs TAB (Token Aggregation Block) + LRSA empilés.\nContrôle la profondeur du réseau.\n[+] Plus élevé → plus de capacité.\n[-] Plus élevé → +VRAM, +temps.\nDéfaut : 8.",
    "catanet_qk_dim": "Dimension des projections Query/Key dans l'attention.\nInflue sur la richesse des features d'attention.\nDéfaut : 36.",
    "catanet_mlp_dim": "Dimension du MLP dans les blocs d'attention.\nDéfaut : 96.",
    "catanet_heads": "Nombre de têtes d'attention multi-head.\nPlus de têtes = attention plus diversifiée.\nDéfaut : 4.",

    # ================= GFISRv2 =================
    "gfisrv2_dim": "Dimension des features internes du réseau.\nPlus élevé = meilleure qualité, plus lourd en VRAM.\nDéfaut : 48.",
    "gfisrv2_n_blocks": "Nombre de GatedCNNBlocks dans le corps du réseau.\nChaque bloc est un GatedCNN avec convolutions décalées (shift).\n[+] Plus de blocs → meilleure reconstruction.\n[-] Plus lent, +VRAM.\nDéfaut : 24.",
    "gfisrv2_expansion_ratio": "Ratio d'expansion des canaux dans les blocs Gated.\nEx: 2.667 (8/3) → largeur intermédiaire = dim × 2.667.\nPlus élevé = plus large, meilleure capacité, +VRAM.\nDéfaut : 2.667 (8/3).",
    "gfisrv2_mid_dim": "Dimension intermédiaire du module d'upsample.\nUtilisé pour les modes pixelshuffle et dysample.\nDéfaut : 32.",
    # ================= FIGSR =================
    "figsr_dim": "Dimension des features internes (largeur du réseau).\nPlus élevé = meilleure qualité, plus lourd en VRAM.\nDéfaut : 48.",
    "figsr_n_blocks": "Nombre de GatedCNNBlocks (corps Fourier-Inception-Gated).\nRépartis en deux moitiés autour d'une unité de Fourier.\n[+] Plus de blocs → meilleure reconstruction.\n[-] Plus lent, +VRAM.\nDéfaut : 24.",
    "figsr_expansion_ratio": "Ratio d'expansion des canaux dans les blocs Gated.\nEx: 2.667 (8/3) → largeur intermédiaire = dim × 2.667.\nPlus élevé = plus large, meilleure capacité, +VRAM.\nDéfaut : 2.667 (8/3).",
    "figsr_mid_dim": "Dimension intermédiaire du module d'upsample.\nUtilisé pour pixelshuffle et dysample.\nDéfaut : 32.",
    "figsr_gc": "Nombre de groupes de canaux dans les convolutions Gated.\nDivise les canaux en groupes indépendants (grouped conv).\n[+] Plus élevé = plus de diversité de features, légèrement +VRAM.\n[-] Doit diviser exactement 'Dim'.\nDéfaut : 8.",
    "figsr_square_kernel_size": "Taille du kernel carré dans les blocs GatedCNN.\nCapture les structures spatiales locales (textures, bords).\n[+] Kernel plus grand → contexte spatial plus large.\n[-] +VRAM, légèrement plus lent.\nDéfaut : 13.",
    "figsr_band_kernel_size": "Taille du kernel bande (directionnel) dans les blocs GatedCNN.\nCapture les structures linéaires et fréquences directionnelles.\n→ Critique pour micro-lignes et deband.\n[+] Kernel plus grand → meilleure capture des bandes fréquentielles.\nDéfaut : 17.",
    # ================= AetherNet =================
    "aether_mlp_ratio": "Ratio d'expansion FFN (GatedConvFFN).\nContrôle la largeur intermédiaire des blocs : hidden = dim × mlp_ratio.\n[+] Plus élevé (ex: 2.0) : Meilleure capacité de représentation.\n[-] Plus lent, légèrement +VRAM.\n[i] Les canaux (embed_dim) et profondeurs (depths) sont fixes selon le variant sélectionné.\nDéfaut : 1.5",
    # ================= Spectral Discriminator (DualFormer) =================
    "spectral_disc_patch_size": "Taille des patchs sur lesquels la FFT est calculée (spectrum_transform).\nL'image est découpée en patchs carrés patch_size×patch_size ; H et W du batch doivent être divisibles par cette valeur.\n[+] Patch plus grand : spectre plus riche en basses fréquences, moins de patchs → un peu plus rapide.\n[-] Patch plus petit : plus sensible au bruit haute fréquence local, plus de patchs → un peu plus lent.\nDéfaut (papier) : 32.",
    "spectral_disc_spec_type": "Type de spectre extrait par FFT.\n* power : |F|² (spectre de puissance, défaut du papier).\n* magnitude : |F| (amplitude).\n* full : magnitude + phase concaténées (double les canaux d'entrée du discriminateur).",
    "spectral_disc_reduction": "Réduction de canaux avant/après la FFT.\n* none : garde les 3 canaux RGB séparés.\n* gray : convertit en luma (0.299R+0.587G+0.114B) avant la FFT.\n* mean : moyenne les spectres par canal après la FFT (1 canal en sortie).",
    "spectral_disc_window": "Fenêtre appliquée à chaque patch avant la FFT (réduit les artefacts de bord/fuite spectrale).\n* none : pas de fenêtrage (défaut).\n* hann : fenêtre de Hann 2D.",
    "spectral_disc_scale": "Mise à l'échelle du spectre de puissance (uniquement utilisé si Spec Type = power).\n* linear : valeurs brutes |F|².\n* log : compresse la dynamique (utile si quelques fréquences dominent visuellement les autres).",
    "spectral_disc_fix_normalize": "Normalisation min-max du spectre.\n* false (par échantillon dans le batch) : chaque image du batch est normalisée séparément — défaut.\n* true (par batch) : une seule normalisation min-max sur tout le batch.",
    "spectral_disc_pool": "Pooling adaptatif avant la tête de classification (réduit à une grille 4×4 fixe, accepte n'importe quelle taille d'entrée).\n* avg : moyenne (défaut, plus stable).\n* max : maximum (plus sensible aux pics locaux).",
    # ================= Projected GAN Discriminator =================
    "projected_disc_cout": "Largeur de canaux (nombre de filtres) des convs de projection cross-channel/cross-scale (CCM/CSM).\nIgnoré si Proj Type = none (pas de projection).\n[+] Plus haut : tête de projection plus capable, +VRAM/+lent.\n[-] Plus bas : plus léger.\nDéfaut (papier) : 64.",
    "projected_disc_expand": "Fait croître la largeur de canaux de projection à travers les 4 échelles du backbone (cout, 2×cout, 4×cout, 8×cout) au lieu d'une largeur fixe partout.\nIgnoré si Proj Type = none.\n* true : croissance par échelle (défaut du papier — la 4e échelle/la plus profonde a le plus de canaux).\n* false : largeur cout fixe à toutes les échelles (plus léger).",
    "projected_disc_proj_type": "Mode de projection des features extraites par le backbone gelé.\n* none : features brutes du backbone directement envoyées à la tête de classification (le plus rapide, le plus faible).\n* ccm : Cross-Channel Mixing — une conv 1×1 par échelle mélange/réduit les canaux avant la tête.\n* csm : Cross-Scale Mixing (défaut du papier, empiriquement le plus fort) — ajoute une fusion en pyramide de features (haut vers bas) par-dessus le CCM, mélangeant l'information entre échelles voisines.",
    "projected_disc_num_discs": "Nombre d'échelles du backbone (sur les 4 disponibles) qui reçoivent chacune leur propre mini-discriminateur.\n1 = seulement l'échelle la plus profonde/sémantique.\n4 = les 4 échelles supervisées (défaut de ce port — le papier utilise souvent 3 dans ses configs d'exemple, mais 4 est le maximum supporté par l'architecture).\n[+] Plus d'échelles : juge à plusieurs niveaux de détail, +VRAM/+lent.\n[-] Moins d'échelles : plus léger, moins de signal.",
    "projected_disc_separable": "Remplace les convs de downsampling standard de la tête de classification par des convs séparables en profondeur (depthwise) + pooling moyen — variante allégée du papier.\n* false : convs standard (défaut, plus de capacité).\n* true : convs séparables (moins de paramètres/VRAM, un peu moins expressif).",
    "projected_disc_patch": "Style PatchGAN pour la tête de classification : arrête le downsampling plus tôt par échelle, gardant un champ réceptif plus local par position au lieu de réduire à une seule décision globale par échelle.\n* false : décision globale par échelle (défaut du papier).\n* true : décisions locales façon PatchGAN (plus proche des discriminateurs PatchGAN classiques SR).",
    "projected_disc_use_diffaug": "Applique la Differentiable Augmentation du papier (luminosité/saturation/contraste aléatoires + translation + cutout) à l'image AVANT le backbone.\nTechnique de data-efficient GAN training (Zhao et al.) qui limite l'overfitting du discriminateur sur de petits datasets.\n* true : activé (défaut du papier).\n* false : désactivé.",
    "projected_disc_interp224": "Redimensionne l'entrée en 224×224 avant de l'envoyer au backbone gelé (résolution native du backbone/du papier).\n* true : activé (défaut du papier — recommandé, le backbone ImageNet gelé a été entraîné à cette échelle).\n* false : désactivé — risque de donner au backbone gelé des tailles d'entrée hors distribution (jamais vues à l'entraînement ImageNet).",
    "projected_disc_pretrained_backbone": "Charge les poids ImageNet pré-entraînés du backbone (téléchargés via timm au premier lancement, ~15-20 Mo, connexion internet requise la première fois, puis mis en cache).\n⚠ Désactiver ceci annule tout l'intérêt de Projected GAN (le prior pré-entraîné EST le mécanisme du papier) — exposé uniquement pour du test hors-ligne/CI, jamais recommandé pour un vrai entraînement.\nDéfaut : true.",
}

# --- TOOLTIPS (ENGLISH) ---
TOOLTIPS_EN = {
    # ================= GENERAL =================
    "name": "Experiment name.\nCreates a folder in 'experiments/'.\nTip: Use a prefix like '4x_MyModel'.",
    "engine": "Training engine.\n- TraiNNer-Redux: Recommended (Active development, most advanced).\n- NeoSR: Alternative (stable, good compatibility).",
    "scale": "Upscaling factor.\nMust exactly match the size difference between your LQ and HQ folders.",
    "use_gan": "Enable GAN mode (Adversarial).\n[+] Advantage: Realistic textures, fine details.\n[-] Risk: Hallucinations, artifacts, instability.",
    "manual_seed": "Random seed.\nFixes randomness for reproducible results.\n- 10: Standard.\n- Random: Changes every run.",

    # ================= DATASETS =================
    "dataroot_gt": "HR folder (Ground Truth).\nPerfect reference images (PNG/JPG).",
    "dataroot_lq": "LQ folder (Low Quality).\nIf empty, the software will generate LQ on-the-fly (OTF) but it is slower.",
    "val_gt": "HR folder for validation.\nUsed to compute PSNR/SSIM during training.",
    "val_lq": "LQ folder for validation.\nMust match the files in the Val HR folder.",
    "val_freq": "Validation frequency (every N iterations).\n[+] Higher (10000+): Faster training (fewer interruptions).\n[-] Lower (1000-5000): Fine tracking of PSNR/SSIM curves and early problem detection.\n[Tip] 5000 for normal tracking, 1000 for debugging.",
    "tile": "Tile size for validation.\nImportant to avoid Out of Memory errors on large images.\n- 0: Full image.\n- 200: Recommended.",
    "resume_state": ".state file to resume a training run.\nUseful after a crash or to continue a model.",
    "pretrain_model": ".pth file for Transfer Learning.\nStarting from a pre-trained model greatly accelerates results.",
    "dataset_mode": "Dataset mode.\n\n• OTF: Generates degradations (noise, blur, JPEG...) on-the-fly\n  from your HQ images only. Recommended for generalization.\n  → Provide: Train HQ (GT) folder only.\n\n• Bicubic: Disables OTF degradations. Simple bicubic downsampling.\n  You must prepare your HQ/LQ pairs yourself.\n  → Provide: Train HQ (GT) AND Train LQ folders (both required).\n  → Best for: clean anime datasets, classic benchmarks (DIV2K×4).\n\n• Paired: Pre-computed HQ and LQ folders with real degradations.\n  → Provide: Train HQ (GT) AND Train LQ folders (both required).",
    "eco_mode": "ECO Training Mode (Efficient Contrastive Optimization, AAAI 2024).\n\nHow it works: at the start of training, the engine uses your reference\nmodel to generate 'clean' LR images, then progressively blends them\nwith your actual degraded LR images.\n  α=0 (start) → reference LR (pretrain model output)\n  α=1 (end)   → original LR (real degradations)\n\nEFFECT: Reduces artifacts from distribution gap between training and inference.\nESPECIALLY effective when fine-tuning an existing model toward\ncomplex real-world degradations.\n\n[!] TraiNNer-Redux only.\n[!] Requires a pretrain model in the 'Pretrain Model' field.",
    "eco_pretrain_path": "REFERENCE model for ECO (.pth or .safetensors).\n\n→ Use the SAME file as your 'Pretrain Model'.\n   This is YOUR already-trained model, not a file from the ECO repo.\n   The ECO repo provides no weights — it is a training technique only.\n\nExample: you are fine-tuning 4xAnime.pth → put 4xAnime.pth HERE too.\nThe engine uses its outputs as clean LR reference at the start of training.",

    # --- AUGMENTATIONS ---
    "aug_mixup": "MixUp: Blends two images by transparency.\nHelps the network understand smooth transitions.",
    "aug_cutmix": "CutMix: Pastes a square from image A onto image B.\nForces the network to look at the whole image, not just easy zones.",
    "aug_resizemix": "ResizeMix: Resizes an image and pastes it into another.\nMore stable variant of CutMix.",
    "aug_cutblur": "CutBlur: Pastes a Low Quality (LQ) region onto a High Quality (HQ) image.\nTeaches the network to handle mixed sharp/blurry zones. Very powerful.",
    "moa_debug": "Save images before/after augmentation in 'debug/moa/'.\nUseful to visually verify augmentations are applied correctly.\n[!] Generates many files — disable after verification.",
    "moa_debug_limit": "Max iterations for which debug images are saved.\nDefault: 100 — saving stops automatically beyond this.",

    # ================= HYPERPARAMETERS (TRAINING) =================
    "batch_size": "Number of images processed at once by the GPU.\nWhat matters for stability is the EFFECTIVE batch = batch × Accumulate: aim for at least 32 (advice from the traiNNer / Janai authors). Below that, gradients are noisy and convergence is very slow.\nFor the same VRAM, prefer a larger patch and raise Accumulate rather than the batch.\n(1080 Ti: batch 4 to 8 + Accumulate 4 to 8.)",
    "patch_size": "Size of image crops seen by the network.\n[+] Higher (96, 128): Better global coherence, learns large structures.\n[-] Lower (32, 48, 64): Saves VRAM, focused on local textures.\n[!] Must be a multiple of the Window Size.",
    "total_iter": "Training lifetime.\n- Finetuning: 50k - 150k.\n- From Scratch: 300k - 500k+.",
    "warmup_iter": "Warmup iterations.\nProgressively ramps up the Learning Rate from 0 to the target value.\n- -1: Disabled (Standard).\n- 5000: Recommended to stabilize large models.",
    "pixel_reduction": "Loss reduction method.\n- Mean: Average of errors (Standard, Stable).\n- Sum: Sum of errors (More aggressive, stronger gradients).",
    "pixel_criterion": "Pixel loss function type.\n\n--- NeoSR ---\n* L1Loss: Absolute error. Gives slightly blurry but stable images.\n* MSELoss (L2): Quadratic error. Even smoother than L1. Can create saturation artifacts.\n* HuberLoss: Hybrid L1/L2 (robust to outliers). Recommended for NeoSR.\n* chc: Clipped Huber + Cosine Similarity. Better color coherence. NeoSR only.\n\n--- TraiNNer-Redux ---\n* charbonnierloss: Smoothed L1 near zero. Recommended Redux (default).\n* l1loss: Standard absolute error.\n* mseloss: Standard quadratic error.\n\n[Recommendation] NeoSR: HuberLoss or chc. Redux: charbonnierloss.",
    "accumulate": "Gradient accumulation: sums N mini-batches before each update.\nEffective batch = batch × Accumulate. Aim for ≥ 32 (e.g. batch 8 × 4).\nCosts time, not VRAM: the way to reach a large batch on a small GPU.",
    "match_lq_colors": "Color correction.\nForces the LQ histogram to match the GT before training.\nFixes sources with washed-out colors.\n\n[!] NeoSR only.",

    "optim_g": "Optimization algorithm (The brain of learning).\n\n--- NeoSR ---\n* Adam / AdamW: Standard, robust. lr=5e-4, betas=[0.9, 0.99].\n* NAdam: Adam + Nesterov momentum. Faster convergence.\n* Adan: State-of-the-Art. 3 betas, lr=5e-4. Slightly heavier VRAM but excellent.\n* AdamW_Win: Winograd variant, mode 'win2'. Experimental.\n* AdamW_SF / Adan_SF: Schedule-Free! No scheduler needed.\n  [!] Set schedule_free=true MANDATORY.\n* SOAP_SF: Preconditioned (Gap-Aware). lr=1e-3 recommended.\n\n--- TraiNNer-Redux ---\n* Adam / AdamW / NAdam / RAdam / SGD: Standard PyTorch optimizers.\n* Adadelta / Adagrad: Adaptive, per-parameter learning rate. Rarely used.\n\n[+] Higher lr → fast convergence but unstable.\n[-] Lower lr → stable but slow.",
    "scheduler": "Learning Rate reduction strategy.\n\n--- NeoSR ---\n* MultiStepLR: Drops LR at milestones. Classic.\n* CosineAnnealing: Cosine descent to eta_min. Excellent for finetuning.\n* CosineAnnealingRestart: Cosine + periodic restarts.\n* CyclicLR / OneCycleLR: Oscillation between bounds.\n[!] Useless with _SF (Schedule-Free) optimizers.\n\n--- TraiNNer-Redux ---\n* MultiStepLR / StepLR: Fixed steps.\n* CosineAnnealingLR: Cosine descent.\n* ExponentialLR: Exponential decay (gamma^epoch).\n* ReduceLROnPlateau: Drops LR when loss plateaus.",
    "lr": "Learning Rate.\n[+] Higher (1e-3, 5e-4): Fast convergence, risk of divergence (exploding loss).\n[-] Lower (1e-4, 5e-5): Learns slowly but more precise for finetuning.\n\nRecommended values:\n- From Scratch: 5e-4\n- Finetuning from pretrain: 1e-4 to 5e-5\n- GAN phase (after PSNR): 1e-4",
    "save_freq": "Automatic save frequency (.pth).\nEx: 5000 = Save every 5000 iterations.\n[+] More frequent: Finer checkpoints, less loss on crash.\n[-] More frequent: More disk usage, heavier experiments folder.",
    "save_img": "Save validation images to disk.\nAllows visual inspection of progress in the 'visualization' folder.\n[+] True: Practical for visual quality auditing.\n[-] True: Can generate many files (~100KB per image × freq).",
    "milestones": "For MultiStepLR: Iterations where LR is divided by gamma.\nEx: '75000, 112500' for a 150k training run.\nGeneral rule: 50% and 75% of total_iter.",

    # ================= SYSTEM / ADVANCED =================
    "use_amp": "Automatic Mixed Precision.\n\n--- NeoSR ---\n[!] False MANDATORY on GTX 1080 Ti (Pascal) — FP16 unstable/crashes.\n[+] FP16 accelerates on RTX 2000/3000/4000.\n\n--- TraiNNer-Redux ---\n[+] Earlier PyTorch 2.7 test: FP16 AMP reached 9.4 it/s on Pascal (sm_61).\n[+] BF16 gives +30% boost on RTX 3000+ (Tensor Cores).\n[+] BF16 also works on Pascal without compile (bf16_nocl mode).\n[!] Difference NeoSR vs Redux: Redux handles AMP FP16 better on older GPUs.",
    "bfloat16": "BF16 (Brain Float) format.\n[+] True: Better stability than FP16.\n[+] RTX 3070 Ti Laptop bench: ultracompact 7.15 it/s (fp16) → 9.33 it/s (bf16) = +30% via Tensor Cores.\n[-] Only works on RTX 3000/4000 (Ampere+) in native mode.\n[i] On Pascal: bf16_nocl (without compile) works at normal speed.",
    "grad_clip": "Gradient Clipping.\nCuts extreme values to avoid NaN (Not a Number) errors.\nEssential for unstable GANs.",
    "grad_clip_max_norm": "Gradient Clipping Max Norm threshold.\nGradients whose norm exceeds this value are scaled down proportionally.\n→ 100: standard, protects against violent spikes (SparkLoss, multi-loss GAN).\n→ 1.0: very aggressive, suited for highly unstable models.\n→ Higher = less restrictive, more permissive.\nDefault: 100.",
    "deterministic": (
        "Deterministic mode (torch.use_deterministic_algorithms).\n\n"
        "[+] Exact reproducibility: same seed → same result on every run.\n"
        "[-] Slows training by 5 to 20% (some CUDA ops have no deterministic impl.).\n"
        "[-] Warnings 'does not have a deterministic implementation' in logs (warn_only=True).\n\n"
        "--- TraiNNer-Redux ---\n"
        "Controlled by the 'deterministic: true/false' field in the YAML.\n\n"
        "--- NeoSR ---\n"
        "Automatically enabled when manual_seed is defined in the TOML.\n"
        "To disable: remove manual_seed from the option file.\n\n"
        "⚠️ Do not enable in production — reserved for reproducibility tests."
    ),
    "ema": "Exponential Moving Average: keeps a 'smoothed' copy of the model (net_g_ema), the weights averaged over about 1 / (1 - decay) iterations.\n\nFree value between 0 and 1 (0 = no EMA, EMA box unticked):\n• 0.99 → ~100 it: follows the model closely, little smoothing\n• 0.995 → ~200 it: in between\n• 0.999 → ~1,000 it: default (BasicSR / traiNNer)\n• 0.9995 → ~2,000 it: smoother, for long runs\n• 0.9999 → ~10,000 it: very smooth, only useful over hundreds of thousands of iterations\n\nA higher decay is more stable but can soften micro-texture (GAN / anime especially). Redux starts with a lower decay (ema_power 0.75) that rises to this value.\nTip: compare net_g and net_g_ema (Comparator tool), or 0 / 0.99 / 0.999 on the same short run.",
    "use_tb_logger": "Enable TensorBoard logs.\nAllows viewing Loss, PSNR curves and validation images.",
    "auto_tensorboard": "Automatically launches TensorBoard at training start.\nOpens http://localhost:6006 in your browser to view curves in real time.\n[+] Passive monitoring without leaving the application.\n[-] Consumes a bit of RAM (~100 MB).",
    "auto_ngrok": "Launches a public Ngrok tunnel for TensorBoard.\nAllows viewing graphs from any device (phone, tablet).\nRequires Ngrok to be installed and configured (ngrok config add-authtoken...).\n[!] The URL changes on every restart.",
    "port_tb": "Port for the TensorBoard server (Default: 6006).\nChange it if the port is already used by another service.",
    "port_ngrok": "Local port targeted by Ngrok (Must match the TB port).",
    "num_gpu": "Number of graphics cards used.\n- 1: Standard.\n- auto: Attempts to use all available cards (Experimental).",
    "fast_matmul": "Enable TF32 precision (Tensor Float 32) via torch.backends.cuda.matmul.fp32_precision.\n[+] Accelerates training on RTX 3000/4000 (Ampere+).\n[-] Minimal precision loss (invisible in SR).\n\n⚠️ With the previous PyTorch 2.7 runtime, this setting failed on the GTX 1080 Ti (missing fp32_precision attribute) and RTX 3070 Ti Laptop.",
    "compile": "Torch Compile (torch.compile).\n[+] JIT compilation of the model — real speed gain at inference.\n[-] Requires Triton — absent on native Windows.\n\n⚠️ On Windows: torch.compile fails systematically:\n   'torch.compile requires triton'\n   → Automatically disabled on Windows.\n[i] Works on Linux / WSL2 with PyTorch + Triton installed.\n[i] Startup time +30-60s on first run (CUDA compilation).",

    # ================= OPTIMIZATION (TRAIN) =================
    "sam": "Sharpness-Aware Minimization (SAM).\nSeeks 'flat' regions of the Loss for perfect generalization.\n[+] Often better results on the test set.\n[-] Training 2x slower (does 2 computations per iteration).",
    "sam_init": "Iteration from which to activate SAM.\nTip: Enable after 50% of training.",
    "eco": "Efficient Computing Optimization.\n[+] Periodically reduces VRAM/Compute usage.\n[-] May slightly disturb final convergence.",
    "eco_init": "Start iteration for ECO mode.",
    "schedule_free": "Schedule-Free mode (Adan/AdamW).\nThe optimizer manages the Learning Rate itself.\n[+] No need to configure Scheduler/Milestones.\n[-] Less control over the end of training.",
    "warmup_steps": "Internal warmup steps for the optimizer.\nDifferent from the global 'Warmup Iter'. Leave at -1 unless expert.",

    # ================= DISCRIMINATOR & GAN =================
    "net_d_type": (
        "Discriminator (Judge) architecture.\n\n"
        "--- NeoSR ---\n"
        "* UNet: Standard, balanced.\n"
        "* PatchGAN: Focused on fine local texture.\n"
        "* MetaGAN: Very powerful, heavy (lots of VRAM).\n"
        "* EA2-FPN: Advanced, good edge/structure detection. The HR patch (LQ patch × scale) must be a multiple of 32.\n"
        "* DUNet: Dense UNet (dense skip connections).\n\n"
        "--- TraiNNer-Redux ---\n"
        "* DUNet: Dense UNet (same as NeoSR).\n"
        "* UNet-SN: UNet + Spectral Normalization (more stable).\n"
        "* MetaGAN2: Version 2 of MetaGAN, very powerful.\n"
        "* PatchGAN-SN: PatchGAN + Spectral Normalization.\n"
        "* MultiPatchGAN-SN: Multi-scale PatchGAN + SN, judges at several resolutions.\n"
        "* VGG-Style: Classic VGG-based discriminator (original ESRGAN).\n"
        "* DocRes-Disc: Simple Conv+LeakyReLU stack (tunable dim/num_blocks/bias), taken from the "
        "DocRes (document restoration) arch — usable as a generic discriminator outside a DocRes "
        "context too.\n\n"
        "* Spectral (DualFormer): Runs on the FOURIER SPECTRUM of the image (per-patch FFT), not the "
        "raw image — same VGG-style architecture as 'VGG-Style' but applied after a spectral "
        "transform. Ported from \"On the Effectiveness of Spectral Discriminators for Perceptual "
        "Quality Improvement\" (ICCV 2023, arxiv.org/abs/2307.12027), DualFormer repo.\n"
        "  [i] In the paper, the best results come from running THIS discriminator IN ADDITION TO a "
        "normal spatial discriminator (e.g. VGG-Style) at the same time, with both losses combined — "
        "NOT as a replacement for a spatial discriminator.\n"
        "  In TraiNNer-Redux, enable the second discriminator (D2) to combine "
        "the spatial and spectral branches.\n\n"
        "* NeXtSRGAN: \"ConvNeXt-based\" discriminator from the NeXtSRGAN paper (The Visual Computer, "
        "2024, doi.org/10.1007/s00371-024-03797-2, official TensorFlow repo PomKlementieff/NeXtSRGAN). "
        "  ⚠ ARCHITECTURE HONESTY: the actual TF code (function DiscriminatorVGG128, verified directly "
        "from the repo) is really a classic VGG128-style stack (5 stages of conv3x3 -> conv4x4 stride-2 "
        "-> BatchNorm, doubling channels) nearly identical to 'VGG-Style' — NOT a real ConvNeXt (no "
        "patchify stem, no depthwise convs, no LayerNorm, no per-stage variable depth). The only two "
        "differences: GELU activation (stages 1-4 only) instead of LeakyReLU, and a "
        "GlobalAveragePooling+Linear(1) head instead of Flatten+2 FC layers (so no fixed 128x128 "
        "input constraint). Ported faithfully to the actual code, not to the paper's name.\n\n"
        "* Projected GAN: Discriminator with a FROZEN PRETRAINED backbone (\"Projected GANs Converge "
        "Faster\", NeurIPS 2021, arxiv.org/pdf/2111.01007, official repo autonomousvision/projected-gan). "
        "Instead of learning to extract features from scratch, it extracts multi-scale features via a "
        "frozen ImageNet backbone (timm tf_efficientnet_lite0) and only trains a small lightweight "
        "classification head on top of it (+ optional cross-channel/cross-scale projection convs) — "
        "notably faster convergence in the paper.\n"
        "  [i] AUTOMATICALLY triggers a download of the pretrained backbone (~15-20 MB) on the first "
        "forward pass, requires internet the first time (cached afterwards).\n"
        "  ⚠ HONESTY: unlike Spectral/NeXtSRGAN, this is NOT an SR-specific technique — it's a general "
        "GAN-training technique (paper tested on FFHQ/LSUN/ImageNet image synthesis, not SR), and its "
        "backbone is trained for ImageNet classification, not for judging SR-specific artifacts. Treat "
        "it as a fast-converging generalist alternative, not an SR-targeted discriminator.\n\n"
        "⚠ Types are NOT interchangeable between engines."
    ),
    "gan_loss_weight": "GAN strength.\n[+] Higher: More details, risk of artifacts.\n[-] Lower: More stable, risk of being too blurry.\nStandard: 0.05",
    "real_label_val": "Target value for real images (1.0).\nSometimes reduced to 0.9 (Label Smoothing) to stabilize.",
    "fake_label_val": "Target value for generated images (0.0).",
    "gan_type": "Adversarial Loss type.\n\n--- NeoSR (gan_opt) ---\n* BCE: Binary Cross-Entropy. Standard, effective, most used.\n* MSE: Mean Squared Error. More stable than BCE, less sharp.\n* Huber: Hybrid L1/MSE. Robust to outliers.\n\n--- TraiNNer-Redux (ganloss) ---\n* vanilla: Equivalent to BCE. Standard.\n* LSGAN: Least Squares. More stable than vanilla.\n* Hinge: Geometric. Gives sharp contours. Used by StyleGAN.\n* WGAN: Wasserstein. Very stable (no crash), slow convergence.\n\n[!] Types are NOT interchangeable between engines.",
    "lr_d": "Discriminator learning rate.\nCurrent recipe (the database): 1e-4, same as the generator, with a DUnet.\nA too strong D creates grain / noise: lower it, or enable adaptive_d.",

    # ================= LOADING =================
    "prefetch_mode": "Data prefetching.\n* Cuda: Fast, uses VRAM.\n* CPU: Slow, saves VRAM.",
    "num_worker": "CPU threads for preparing images.\n1080 Ti: Set between 2 and 4.\nToo high = CPU overload.",

    # ================= LOSSES (LOSS FUNCTIONS) =================
    "loss_pixel": "Pixel Loss (L1 / L2 / Huber / CHC).\nThe foundation of all training. Forces the image to be mathematically close to the target pixel by pixel.\n\n--- NeoSR ---\nTypes: L1Loss, MSELoss (L2), HuberLoss, chc (Clipped Huber + Cosine Similarity).\nchc improves color coherence and reduces noise.\n\n--- Redux ---\nTypes: l1loss, mseloss, charbonnierloss (Charbonnier = smoothed L1, recommended).\n\n[+] Increase weight → image more mathematically faithful.\n[-] Too much weight → blurry image (loses fine textures).",
    "loss_percep": "Perceptual Loss (VGG19).\nUses a pre-trained VGG network to compare visual 'features'.\nCreates structural sharpness and realistic textures.\n\n--- NeoSR ---\nOptions: criterion (l1/l2/huber/chc), patchloss (Patch Loss for local focus), ipk (Image Patch Kernel).\nlayer_weights: conv1_2=0.1, conv3_4=1.0, conv4_4=1.0, conv5_4=1.0.\n\n--- Redux ---\nType: perceptualloss. Includes Focal Distribution (num_proj_fd) + FP16 variant.\ncriterion: charbonnier (default), l1.\n\n[+] Increase → sharper textures, fine details.\n[-] Too much weight → artifacts, hallucinations.\n[!] Consumes +1-2 GB VRAM (loads VGG19).\n\n--- Advice (Discord, 2026) ---\nWith GAN: 0.01 to 0.02. At 1.0 (with MS-SSIM 1.0) it destroys texture.",
    "loss_percep_anime": "Perceptual Anime Loss (ResNet50).\nPerceptual loss specialized for animation (ported from APISR).\nUses ResNet50 trained on diverse data — much better than VGG for anime.\n\nBackbone: ResNet50 (anime-specific intermediate layers).\ncriterion: l1 (default).\n\n[+] Far superior to VGG for anime (flat colors, sharp edges).\n[+] Less texture hallucination on uniform areas.\n[+] Complementary to or replaces SparK FD.\n[!] TraiNNer-Redux only.",
    "percep_criterion": "Comparison method for VGG Perceptual.\n- L1: Strict, very sharp. Risk of checkerboard artifacts.\n- L2/MSE: Softer, fewer artifacts.\n- Huber: Hybrid L1/L2, robust to outliers. Recommended NeoSR.\n- Charbonnier: Like L1 but smoothed. Recommended Redux.\n- CHC: Clipped Huber + Cosine Similarity (NeoSR only).",
    "percep_layer": "VGG layer used to extract features.\n* conv1_2 (0.1): Very local — noise, grain, pixels.\n* conv2_2 (0.1): Fine textures — lines, edges.\n* conv3_4 (1.0): Medium shapes — standard.\n* conv4_4 (1.0): Complex textures — recommended SR.\n* conv5_4 (1.0): Semantic/abstract — recommended GAN.\n\nHigher weight = this layer influences the result more.",
    "fdl_model": "Model for FDL (Frequency Distribution Loss).\n- vgg: VGG19, classic, good for structure.\n- dinov2: Facebook Transformer. Better understanding of textures and semantics.\n- resnet: ResNet101, alternative.\n- effnet: EfficientNet v1.\n\nnum_proj: number of projections (24 by default, 256 in the original paper).\n[+] More projections → better perceptual quality.\n[-] Slower (heavy performance hit).",

    "loss_wavelet": "Wavelet Guided Loss (WGSR).\nSeparates high and low frequencies via wavelets.\nGreatly stabilizes GANs by guiding each component separately.\n\n[!] Best in finetuning (enable after ~40K iters via wavelet_init).\n[!] NeoSR only.",
    "weight_loss_wavelet": "Wavelet Loss weight.",
    "wavelet_init": "Wavelet Loss activation delay (iterations).\nEx: 80000 = activates only after 80K iters.\nRecommended: train at least 40K before enabling.",
    "loss_fdl": "Frequency Distribution Loss (FDL).\nPerceptual loss based on frequency distribution.\nBackbones: DINOv2, VGG19, ResNet101, EfficientNet.\n\n[+] Excellent for restoring grain and complex textures.\n[+] Complementary to Perceptual Loss.\n[-] Heavy computation (num_proj=24 vs 256 original).\n[!] NeoSR only.",
    "loss_spark": "SparK Perceptual Loss.\nPerceptual loss based on InceptionNext (MetaNeXt, pretrained) features.\n\nTwo criteria:\n- fd: Fourier Domain sliced Wasserstein (magnitude + phase) — recommended.\n- charbonnier: Charbonnier on raw feature maps.\n\nWeights are automatically downloaded (~200 MB) from GitHub if path is empty.\n\n[+] Rich texture, effective on grain and fine details.\n[+] Complementary to L1 or Charbonnier.\n[!] TraiNNer-Redux only.",
    "thicklines_prob": "ThickLines — thickens the LQ's lines/edges (custom Redux filter).\nSimulates bolder strokes / loss of line finesse.\n\n[+] Higher: the model learns to REFINE thick lines → useful for anime / line-art.\n[-] 0 = disabled.\n[!] TraiNNer-Redux only.",
    "lq_usm": "LQ Unsharp Mask — applies a sharpening mask (USM) to the LQ before training.\nSimulates an already over-sharpened source (edge halos).\n\n[+] Enable: forces the model to handle over-sharpening of real sources.\n[!] Niche — mainly if your source LQs are already sharpened. TraiNNer-Redux only.",
    "lq_usm_radius_range": "Range of the radius (px) of the USM's internal blur applied to the LQ.\nA radius is randomly drawn from this range per image.\n\n[+] Larger radius: wider halos.\n[-] Smaller radius: finer effect.",
    "loss_linedistiller": "LineDistiller Loss ★.\nSpecialized loss to preserve and sharpen LINES / edges (ideal for anime & line-art).\nCompares generated edges to the target's via a line-detection model.\n\n[+] Higher weight: sharper, cleaner, more continuous lines.\n[-] Lower / 0: less attention to edges.\n[!] TraiNNer-Redux only.",
    "loss_percep_fp16": "Perceptual FP16 Loss ★.\nPerceptual (VGG) loss computed in half precision (FP16) to save VRAM and run faster.\nSame role as the standard Perceptual loss but lighter.\n\n[+] Higher: more realistic textures, fine details preserved.\n[-] Lower / 0: less perceptual effect.\n[+] FP16 = ~2× less VRAM than standard perceptual.\n[!] TraiNNer-Redux only.",
    "loss_aesop": "AESOP Loss ★ (structure-oriented perceptual).\nCompares the global organization (shapes, structure) rather than isolated pixels.\n\n[+] Higher: better structural coherence, fewer distortions.\n[-] Lower / 0: less structure constraint.\n[!] TraiNNer-Redux only.",
    "loss_bcedice": "BCE + Dice Loss ★.\nBinary Cross-Entropy + Dice combination, ideal for sharp areas / masks / binary line-art.\nTwo tunable weights: bce (per-pixel) and dice (region overlap).\n\n[+] Higher: crisper edges and flats.\n[-] Lower / 0: reduced effect.\n[!] TraiNNer-Redux only.",
    "spark_max_score": "SparK Clamp (Max Score).\nCap applied to the raw score before weight multiplication.\n\nIn fd mode, extreme patches (severe banding, oversharp) produce explosive FFT magnitudes → spikes > 500 in logs.\nThe clamp bounds these spikes without disabling the loss.\n\n→ 50.0: recommended (max logged ≈ 10.0 with weight=0.2).\n→ 0 or empty: clamp disabled.\n→ Lower = more restrictive.",
    "loss_ldl": "LDL Loss (Local Discriminative Learning).\nPenalizes artifacts in high-frequency regions (details).\ncriterion: l1, l2, huber. ksize: kernel size (7 by default).\n\n[+] Preserves fine details without blurring.\n[+] Good complement to L1.\n[!] Available NeoSR and Redux.",
    "loss_consistency": "Consistency Loss.\nForces color and brightness coherence between output and target.\nUses Oklab and CIE L* color spaces + Cosine Similarity.\n\nOptions: blur (smoothing), cosim (cosine similarity), saturation/brightness.\nmatch_lq_colors: match LQ colors instead of GT.\n\n[!] NeoSR only.",
    "loss_edge": "Edge Loss — penalizes errors on contours and high frequencies.\n\n• NeoSR: EdgeLoss (Gradient-Weighted, GW Loss) — criterion l1/l2/huber/chc, corner option.\n• TraiNNer-Redux: SobelEdgeLoss (Sobel X+Y on luma, MSE on gradient magnitude) — native dev.\n\n[+] Sharper lines, better preservation of high frequencies.\n[+] Complementary to Charbonnier/L1.\n[✅] Compatible with NeoSR AND TraiNNer-Redux.",
    "loss_mssim": "MS-SSIM Loss (Multi-Scale SSIM).\nMeasures structural similarity at multiple scales.\n\n--- NeoSR ---\nOptions: window_size=11, sigma=1.5, K1=0.01, K2=0.03.\n\n--- Redux ---\nType: mssimloss. Options: channels=3, downsample=false, is_prod=true, color_space=yiq.\nVariant sssiml1 available (combines SSIM + L1).\n\n[+] Better than L1 for perceived structure.\n[-] May slightly smooth very fine details.\n\n--- Advice (Discord, 2026) ---\nNot during the L1 / Charbonnier pretrain (stage 1). Afterwards ~0.5 (the database's recipe).",
    "loss_dists": "DISTS Loss.\nMeasures texture/structure distance via VGG16.\n\n[+] Excellent tolerance for textures (grain, grass) unlike LPIPS.\n[+] Can be used alone as perceptual loss.\n[-] Consumes VRAM (+VGG16).\n[!] Available NeoSR (dists_loss) and Redux (distsloss).",
    "loss_msswd": "Multiscale Sliced Wasserstein Distance.\nColor coherence loss based on Wasserstein distance.\nnum_scale=3, num_proj=24 (128 in the paper).\n\n[+] Ideal for random textures (grass, water, asphalt).\n[+] Complementary to Consistency Loss.\n[-] Heavy computation.\n[!] NeoSR only.",
    "loss_ff": "Focal Frequency Loss (FFL).\nForces the network to generate missing frequencies in the spectrum.\nalpha=1.0, patch_factor=1, ave_spectrum=true.\n\n[+] Recovers high frequencies (hard details).\n[-] Can cause instabilities without pretrain.\n[!] Available NeoSR (ff_loss) and Redux (ffloss).",
    "loss_ncc": "NCC Loss (Normalized Cross-Correlation).\nMeasures normalized correlation between output and target.\n\n[+] Robust to contrast/brightness changes.\n[!] NeoSR only.",
    "loss_kl": "KL Loss (Kullback-Leibler Divergence).\nMeasures statistical divergence between distributions.\n\n[!] Enable ONLY with a pretrain. From scratch → NaN/incorrect results.\n[!] NeoSR only.",
    "loss_gan": "GAN Loss.\nThe discriminator forces the generator to produce realistic images.\n\n--- NeoSR ---\nTypes: bce (default), mse, huber.\n\n--- Redux ---\nType: ganloss. gan_type: vanilla (default).\nmultiscaleganloss: multi-scale for better details.\n\n[+] Sharp and realistic textures.\n[-] +30% VRAM, unstable training, risk of artifacts.\nRecommended weight: 0.1–0.3.",

    # Redux-specific losses
    "loss_hsluv": "HSLuv Loss (Redux only).\nMeasures color difference in HSLuv color space (perceptually uniform).\nhue_weight=0.33, saturation_weight=0.33, lightness_weight=0.33.\n\n[+] Better color reproduction than L1/L2.\n[+] Separate weights for hue/saturation/lightness.",
    "loss_cosim": "Cosine Similarity Loss (Redux only).\nMeasures the angle between pixel vectors.\ncosim_lambda=5.\n\n[+] Good for global color coherence.",
    "loss_color": "Color Loss (Redux only).\nPenalizes color shifts between output and target.\ncriterion: l1.\n\n[+] Prevents chromatic drift.",
    "loss_gv": "Gradient Variance Loss (Redux only).\nEncourages smooth gradients in the image.\npatch_size=16, criterion=charbonnier.\n\n[+] Reduces edge artifacts.\n[+] Good complement to Perceptual Loss.",
    "loss_contextual": "Contextual Loss (Redux only).\nCompares local patches via VGG19.\ndistance_type=cosine, band_width=0.5.\n\n[+] Tolerates small spatial shifts.\n[-] Very heavy computation.",
    "loss_luma": "Luma Loss (Redux only).\nPenalizes luminance errors only.\ncriterion: l1.\n\n[+] Useful if colors are good but brightness deviates.",

    # ================= METRICS =================
    "metric_psnr": "Peak Signal-to-Noise Ratio.\nMathematical measure of pixel-by-pixel fidelity.\n[+] Universal standard, fast to compute.\n[-] Does not detect blur (a blurry image can have a good PSNR).\n[-] Does not always correlate with perceived quality.",
    "metric_ssim": "Structural Similarity.\n[+] Measures structure, contrast and luminance.\n[+] Closer to human perception than PSNR.\n[-] Still limited for fine textures.",
    "metric_dists": "DISTS Metric.\n[+] Measures texture quality (grain, details, realism).\n[+] Closer to human judgment than PSNR/SSIM.\n[-] Slower to compute.",
    "metric_lpips": "LPIPS (Perceptual).\nMeasures visual distance (Lower = Better). <0.10 is excellent.",
    "metric_niqe": "NIQE (Naturalness).\nNo-Reference score. Evaluates whether the image looks 'natural' without comparing it.",

    # ================= DEGRADATIONS (OTF) =================
    "deg_level": "Degradation profile (Preset).\nSelecting a level will automatically adjust the sliders below.\n- Light: Light cleanup.\n- Medium: Standard.\n- Heavy: Extreme restoration.",
    "deg_shuffle_prob": "Probability of shuffling the degradation order (Blur/Resize/Noise).\nAllows covering more real-world cases.",
    "final_sinc_prob": "Sinc filter (Ringing/Gibbs).\nSimulates echoes around lines (typical of old anime/DVD).\n[+] Essential for cleaning up old encodings.",

    # --- STAGE 1 ---
    "resize_prob": "Probabilities [Up, Down, Keep].\nEx: [0.2, 0.7, 0.1] = 20% Upscale, 70% Downscale, 10% Original size.",
    "resize_range": "Resize range [Min, Max].\nEx: [0.3, 1.5] = Image can be reduced to 30% or enlarged to 150%.",
    "gaussian_noise_prob": "Probability of applying Gaussian noise (Standard grain).",
    "noise_range": "Noise intensity [Min, Max] (Sigma).\nEx: [0, 15] = From clean to very noisy.",
    "poisson_scale_range": "Poisson noise (Shot Noise).\nSimulates digital sensor noise (depends on luminosity).",
    "gray_noise_prob": "Probability that the noise is black & white (instead of RGB color).",
    "blur_prob": "Probability of applying blur.",
    "blur_kernel_size": "Physical size of the blur kernel (Odd number).\n[+] Large (21): Very wide/soft blur.\n[-] Small (7): Light/sharp blur.",
    "blur_sigma": "Blur standard deviation [Min, Max].\nControls the actual blur intensity.",
    "kernel_list": "Possible blur types (Iso, Aniso, Plateau...).\nThe longer the list, the better the model generalizes.",
    "kernel_prob": "Probabilities associated with the list above.",
    "betag_range": "Blur shape (Generalized Gaussian).\nControls whether the blur is sharp or flat.",
    "betap_range": "Blur shape (Plateau).\nControls the width of the central plateau of the kernel.",
    "sinc_prob": "Probability of applying a Sinc (Ringing) kernel in the blur stage.",

    # --- STAGE 2 ---
    "second_blur_prob": "Probability of enabling the 2nd degradation stage.\nSimulates an already compressed image being re-encoded.",
    "resize_prob2": "Resize Probabilities (Pass 2).",
    "resize_range2": "Resize Range (Pass 2).",
    "blur_kernel_size2": "Blur Kernel Size (Pass 2).",
    "blur_sigma2": "Blur Intensity (Pass 2).",
    "compression_prob2": "Compression Probability (Pass 2).",
    "gaussian_noise_prob2": "Noise Probability (Pass 2).",
    "noise_range2": "Noise Intensity (Pass 2).",
    "poisson_scale_range2": "Poisson Noise (Pass 2).",
    "gray_noise_prob2": "Gray Noise (Pass 2).",
    "sinc_prob2": "Sinc Probability (Pass 2).",
    "betag_range2": "Beta G (Pass 2).",
    "betap_range2": "Beta P (Pass 2).",

    # --- COMPRESSION STAGE 1 ---
    "compression_prob": "Probability of applying compression (JPEG or WebP) at pass 1.\n[+] Simulates degradation by video stream compression.",
    "compression_range": "Compression quality range [Min, Max].\nEx: [30, 95]. 30 = heavily compressed (blocks), 95 = clean.",

    # --- FINAL ---
    "jpeg_prob": "Probability of applying final JPEG compression.",
    "jpeg_range": "JPEG quality range [Min, Max].\nKeep the minimum ≥ 40: below that (e.g. 20-30), blocking is so strong that the model learns to erase detail (\"anti-detail\").\nE.g.: [40, 95].",
    "jpeg_prob2": "Probability of a second JPEG pass (Stage 2, after the final resize) — simulates successive re-encoding. At 1.0, applies to EVERY training image: can destroy fine repetitive detail (grain, thin lines) if set too high.",
    "jpeg_range2": "Range for double JPEG (Simulation of successive recordings).",
    "sinc_prob": "Probability that a sinc (ringing) blur kernel replaces a classic iso/aniso/plateau kernel (Stage 1). Different from the final Sinc (end-of-chain global ringing).",
    "sinc_prob2": "Same as sinc_prob but for Stage 2.",
    "betag_range": "Shape range (beta) of 'generalized' blur kernels (Stage 1). Controls how far the kernel departs from a classic Gaussian.",
    "betap_range": "Shape range (beta) of 'plateau' blur kernels (Stage 1).",
    "betag_range2": "Same as betag_range but for Stage 2.",
    "betap_range2": "Same as betap_range but for Stage 2.",

    # --- QUANTIZATION / BANDING (OTF Custom) ---
    "banding_prob": "Probability of applying a banding effect (quantized gradients).\n\nBanding simulates old sources (DVD, old encodings, screencaps).\nIn OTF mode, injected after the main degradations.\n\n[+] Improves robustness to sources with color bands.\n[+] Essential for anime / old video datasets.\n[-] Slightly slows data loading.",
    "banding_levels_range": "Range of quantization levels for banding [Min, Max].\nEx: [16, 64].\n- Low (8-16): Very visible banding, like old GIFs.\n- Medium (32-64): Subtle banding, typical of old H.264 encoding.\n- High (128+): Very light effect, almost imperceptible.",
    "smooth_banding_prob": "Probability of encoder-style banding restricted to flat areas (gradients, skies, shading).\nOnly luma is quantized and only where the image is flat: lines and textures are untouched.\n[+] Teaches the model to smooth gradient steps (deband) without softening lines. Recommended: 0.2-0.35.",
    "smooth_banding_levels_range": "Luma level count [Min, Max] for flat-area banding.\n- 48: steps of ~5 8-bit levels (visible banding).\n- 128: steps of ~2 levels (subtle banding, typical of Blu-ray/web).",
    "smooth_banding_dark_prob": "Share of draws quantized in linear light: steps get larger in dark tones,\nlike the dark-gradient banding of Blu-ray/web encodes. 0.5 = half of the cases.",
    "posterize_prob": "Probability of applying a posterization effect (level reduction per channel).\n\nPosterization is more aggressive than banding — reduces levels in each R/G/B channel independently.\n\n[+] Simulates sources with reduced color depth.\n[+] Complementary to banding to cover more real defects.\n[-] Can create strong visual artifacts if bits are too low.",
    "posterize_bits_range": "Range of bits for posterization [Min, Max].\nEx: [3, 6].\n- 2-3 bits: Very visible 'cartoon' poster (4-8 colors per channel).\n- 4-5 bits: Moderate degradation, simulates lossy encodings.\n- 6-7 bits: Very subtle effect.",

    # --- OPTICAL / ANALOG (OTF Custom) ---
    "chroma_prob": "Probability of applying 4:2:0 chroma subsampling.\n\nSimulates YCbCr video compression (JPEG, MPEG, DVD). Colored edges are blurred horizontally and vertically.\n\n[+] Very realistic for video/screencap sources.\n[+] Fast — no parameters to adjust.\n[-] No effect on grayscale images.",
    "ca_prob": "Probability of applying chromatic aberration.\n\nShifts the R and B channels in opposite directions (horizontal), simulating a poor quality lens or old camera.\n\n[+] Adds a realistic optical defect.\n[+] Complementary to other degradations for CRT/VHS data.\n[-] Can create visible color fringes at strong shifts.",
    "ca_shift_range": "Pixel shift range for chromatic aberration [Min, Max].\nEx: [1, 5].\n- 1-2 px: Subtle effect, nearly imperceptible.\n- 3-5 px: Visible color fringe on edges.\n- 6+ px: Strong effect, like old scanner or poor optics.",
    "halation_prob": "Probability of applying a film halation effect.\n\nVery bright areas 'bleed' a warm glow into neighboring pixels, as seen on photographic film or CRTs.\n\n[+] Essential for cinema/old-school anime datasets.\n[+] Gives an organic character to the image.\n[-] Can saturate highlights if strength is too high.",
    "halation_strength_range": "Halation intensity range [Min, Max].\nEx: [0.05, 0.3].\n- 0.05-0.1: Very subtle glow, realistic film.\n- 0.15-0.3: Visible bloom, typical super-8 or old reel.\n- 0.5+: Stylized effect, not realistic.",
    "salt_pepper_prob": "Probability of applying salt & pepper noise.\n\nRandom white (salt) or black (pepper) pixels, typical of degraded analog sensors, old CCDs, or corrupted transmissions.\n\n[+] Simulates old scanners and basic digital cameras.\n[+] Very different from Gaussian noise — trains the model to ignore isolated pixels.\n[-] Visually intrusive if amount is too high.",
    "salt_pepper_amount_range": "Range of proportion of affected pixels [Min, Max].\nEx: [0.001, 0.05].\n- 0.001-0.005: Very discreet noise (1 pixel in 200-1000).\n- 0.01-0.03: Moderate noise, visible but realistic.\n- 0.05+: Strong noise, heavily degraded images.",
    "vhs_prob": "Probability of applying VHS/analog artifacts.\n\nCombines: chroma bleeding (shifted G/B channels), horizontal line dropouts simulating failed read heads.\n\n[+] Essential for datasets from VHS recordings, tapes, old TV captures.\n[+] Covers multiple real defects in a single effect.\n[-] Can interact with chroma_subsampling — both together = very strong effect.",
    "vhs_strength_range": "VHS artifact intensity range [Min, Max].\nEx: [0.1, 0.5].\n- 0.1-0.2: Light bleeding, rare lines.\n- 0.3-0.5: Clearly visible VHS effects.\n- 0.7+: Very damaged tape, not realistic.",
    "aliasing_prob": "Probability of applying aliasing on lines.\n\nDownscale + nearest-neighbor upscale creates staircase artifacts on diagonal edges and thin lines — typical of insufficient resolution or brutal resize.\n\n[+] Trains the model to restore sharp edges from scalar artifacts.\n[+] Useful for low-resolution sources brutally upscaled (pixel art, old scans, screenshots).\n[-] At high probability can mask image structures.",
    "aliasing_scale_range": "Scale factor range for aliasing [Min, Max].\nEx: [0.5, 0.85].\n- 0.85-0.95: Subtle aliasing, slightly pixelated edges.\n- 0.65-0.80: Visible staircase artifacts on diagonals.\n- 0.5-0.6: Strong aliasing, marked pixelation.",
    "interlace_weave_prob": "Probability of applying Weave interlacing.\n\nReplaces odd lines with those from a vertically shifted field → creates 'comb teeth' on diagonal edges. Most identifiable artifact from interlaced video (VHS, MPEG-2 SD, non-deinterlaced DVD).\n\n[+] Essential for datasets from TV captures, VHS, or interlaced DVDs.\n[+] Very recognizable artifact — trains the model effectively.",
    "interlace_weave_strength_range": "Weave effect intensity [Min, Max].\n1.0 = full interlacing, 0.5 = 50/50 blend.",
    "interlace_flicker_prob": "Probability of applying field flicker.\n\nAlternates brighter even lines and darker odd lines, simulating 50/60 Hz brightness variation of interlaced CRT televisions.\n\n[+] Subtle but realistic — improves robustness on PAL/NTSC TV sources.",
    "interlace_flicker_strength_range": "Flicker intensity [Min, Max].\nEx: [0.1, 0.4]. 0.4 = even line +40%, odd line -40%.",
    "interlace_blend_prob": "Probability of applying field blending.\n\nBlends the image with a vertically shifted version, simulating ghosting between two interlaced fields or averaging deinterlacing (bob filter).\n\n[+] Simulates the motion blur typical of low-end deinterlacers.",
    "interlace_blend_strength_range": "Blending intensity [Min, Max].\n1.0 = maximum blend (strong ghost), 0.3 = light ghosting.",
    "film_grain_prob": "Probability of applying cinema grain.\n\nLuminance-dependent grain (strong in midtones, weak in pure blacks and highlights) — reproduces real film behavior. Can use coarse grain (size > 1) for 8mm or 16mm films.\n\n[+] Very different from Gaussian noise — trains the model to distinguish grain from signal.",
    "film_grain_strength_range": "Cinema grain intensity [Min, Max].\nEx: [0.03, 0.12]. 0.12 = visible 16mm film grain.",
    "film_grain_size_range": "Grain size in pixels [Min, Max].\nEx: [1, 2].\n- 1: Fine grain (35mm, digital).\n- 2-3: Medium grain (16mm).\n- 4+: Very coarse grain (Super-8, telecine).",
    "oversharp_prob": "Probability of applying over-sharpening (USM halos).\n\nSimulates edge halos generated by an overly aggressive Unsharp Mask filter — an artifact ubiquitous in consumer cameras, video compression pipelines, and basic upscalers.\n\n[+] Very useful for datasets from consumer cameras or re-encoded YouTube videos.\n[+] Forces the model to recognize halos as artifacts, not as signal.",
    "oversharp_strength_range": "Over-sharpening halo intensity [Min, Max].\nEx: [0.5, 2.0]. 2.0 = very visible halos (low-end camera).",
    "scanlines_prob": "Probability of applying CRT scanlines.\n\nDarkens every N lines, simulating the black lines between phosphor rows on a CRT screen. Classic artifact from captures of retro games, emulators, or tube televisions.\n\n[+] Useful for retro game or CRT-scanned content datasets.",
    "scanlines_strength_range": "Scanline darkening intensity [Min, Max].\nEx: [0.2, 0.5]. 0.5 = line darkened by 50%.",
    "scanlines_spacing_range": "Spacing between dark scanlines in lines [Min, Max].\nEx: [2, 4].\n- 2: One dark line every 2 (very pronounced effect).\n- 4: One dark line every 4 (subtle).",

    # ── Custom 3 ────────────────────────────────────────────────────────────────
    "screentone_prob": "Probability of applying a halftone screentone pattern.\nSimulates manga/comic dot printing patterns.\n[+] Essential for manga/digital scan datasets.",
    "screentone_dot_size": "Cell size of the halftone grid [Min, Max] in pixels.\nEx: [7, 15]. Small = fine grid (hi-res print). Large = visible dots (old scan).",
    "screentone_angle": "Rotation angle of the halftone grid in degrees [Min, Max].\nEx: [0, 90]. Varies to avoid uniform moiré.",
    "screentone_dot_type": "Shape of the screentone dots.\ncircle: Standard manga. square: Digital print. cross: Engraving/Western comics effect.",
    "screentone_color_space": "Color space for the screentone pattern.\nrgb: All channels. gray: Luminance only (more realistic).",
    "dithering_prob": "Probability of applying color dithering.\nSimulates palette reduction (retro games, GIF, 8-bit palettes).\n[+] Useful for retro game screenshots or 8-bit exports.",
    "dithering_color_ch": "Number of colors for dithering [Min, Max].\nEx: [2, 8]. 2 = black & white, 8 = reduced palette.",
    "dithering_type": "Dithering algorithm.\nfloyd_steinberg: Classic error diffusion — recommended.\nordered: Bayer dithering (regular pattern).\nquantize: Simple reduction without diffusion.\natkinson: Light dithering (original Apple Mac).",
    "dct_block_prob": "Probability of applying a codec-style DCT block degradation (inspired by ArtCNN v1.6.2's changelog — our own implementation, not an official port, technique never published).\n4×4 DCT (like AVC/HEVC/AV1, not JPEG's 8×8) + radial quantisation table (depends only on distance from the DC frequency, not the standard JPEG table).\n[+] Finer, more \"generic codec\" block artifacts than the classic JPEG degradation already present elsewhere — complementary, not a replacement.",
    "dct_block_quality_range": "JPEG-style quality [Min, Max], 1-100.\nLow = strong quantisation (visible blocks, detail loss). High = near-transparent.\nEx: [20, 80] for a good spread of intensities.",
    "dct_block_size_range": "Transform block size [Min, Max].\n4 = AVC/HEVC-style (recommended, matches the ArtCNN description). 8 = classic JPEG-style.",
    "dct_block_chroma_scale_range": "Extra quantisation factor for Cb/Cr (chroma) vs Y (luma) [Min, Max].\n1.0 = same quantisation as luma. 2.0 = chroma 2× coarser (standard codec convention, the eye is less sensitive to chroma).",
    "dct_block_yuv": "RGB→YCbCr conversion matrix used before the DCT transform.\n601 = SD/DVD. 709 = HD standard. 2020 = 4K/HDR.",
    "pixelate_prob": "Probability of applying pixelation.\nNearest-neighbor downsample then upsample → visible block artifacts.\n[+] Simulates low-res assets, retro games, compressed web images.",
    "pixelate_size": "Pixelation block size [Min, Max] in pixels.\nEx: [2, 16]. 2 = light block blur. 16 = large '8-bit' pixels.",
    "sin_prob": "Probability of applying a sinusoidal brightness ripple.\nSimulates video compression artifacts or analog interference.\n[+] Useful for compressed video or TV capture datasets.",
    "sin_shape": "Ripple period in pixels [Min, Max].\nEx: [100, 600]. Small = tight waves. Large = slow drift.",
    "sin_alpha": "Ripple amplitude [Min, Max] (fraction of 255).\nEx: [0.1, 0.4]. 0.1 = subtle. 0.4 = clearly visible.",
    "sin_bias": "Wave phase offset via random noise [Min, Max] × π.\nEx: [0.8, 1.2]. Varies the wave starting position.",
    "sin_orientation": "Ripple direction.\nhorizontal: Vertical bands. vertical: Horizontal bands. random: Random per image.",
    "subsampling_prob": "Probability of applying configurable chroma subsampling (wtp-style).\nAdvanced version with custom YUV matrix and format.\n[+] More accurate than standard chroma_prob for specific video encodings.",
    "subsampling_format": "Chroma subsampling format.\n4:4:4: No reduction. 4:2:2: ×2 horizontal. 4:2:0: ×2 H+V (standard JPEG). 4:1:1: Heavy horizontal.",
    "subsampling_yuv": "YUV conversion matrix.\n601 = SD/legacy. 709 = HD. 2020 = UHD.",

    # ── Custom 4 ────────────────────────────────────────────────────────────────
    "color_level_prob": "Probability of applying color levels adjustment.\nSimulates dark/bright or compressed dynamic range images.\n[+] Robustness to sources with non-neutral histogram.",
    "color_level_high": "Maximum output level [Min, Max] (0–255).\nEx: [220, 255]. 220 = slightly washed-out image.",
    "color_level_low": "Minimum output level [Min, Max] (0–255).\nEx: [0, 35]. 35 = gray veil (cheap or aged source).",
    "color_level_gamma": "Gamma correction [Min, Max].\nEx: [0.7, 1.5]. <1.0 = darker image. >1.0 = lighter image.",
    "wtp_halo_prob": "Probability of applying ringing/halo artifacts (wtp-style).\nAmplifies high-frequency edges — aggressive over-sharpening common in cheap cameras and heavy JPEG.\n[+] Crucial for screenshot or over-sharpened video datasets.",
    "wtp_halo_strength": "Halo/ringing intensity [Min, Max].\nEx: [0.1, 0.5]. 0.5 = clearly visible halos around edges.",
    "wtp_halo_radius": "Blur kernel radius for halo generation [Min, Max] in pixels.\nEx: [3, 12]. Large = wider halos (global over-sharpening).",
    "saturation_prob": "Probability of applying a saturation adjustment.\nSimulates over-saturated (aggressive TV setting) or desaturated (old scan) images.\n[+] Robustness to sources with non-neutral saturation.",
    "saturation_range": "Saturation factor range [Min, Max].\nEx: [0.3, 1.8]. <1.0 = desaturation. >1.0 = over-saturation. 1.0 = neutral.",
    "shift_prob": "Probability of applying pixel shift (glitch).\nShifts all pixels along an axis — simulates compression errors or CCD artifacts.\n[+] Useful for glitched captures or old encoding datasets.",
    "shift_range": "Shift amplitude in pixels [Min, Max].\nEx: [1, 8]. Small = subtle glitch. Large = visible offset.",
    "shift_axis": "Pixel shift axis.\nhorizontal: Lateral glitch. vertical: Vertical glitch. both: Combined.",

    # ── NEW: DiscBlur / Vignette / QuantizeDepth / Coupled Clusters ──────────────
    "disc_blur_prob": "Probability of applying bokeh/defocus blur (disc blur).\nApproximates a disk kernel — simulates missed focus or cheap optics.\n[+] Realistic for out-of-focus photo datasets.\n[+] Different from Gaussian: less smooth edges, more 'photographic'.",
    "disc_blur_radius_range": "Defocus blur radius [Min, Max] in pixels.\nEx: [2, 8]. 2 = slight defocus. 8 = strong out-of-focus.",
    "vignette_prob": "Probability of applying lens vignetting.\nGradually darkens image edges — very common on cheap lenses and old film.\n[+] Very realistic for smartphone, cheap lens, or film photos.",
    "vignette_strength_range": "Vignette intensity [Min, Max].\nEx: [0.2, 0.6]. 0.6 = very dark corners (old/cheap lens).",
    "vignette_radius_range": "Clear zone radius [Min, Max] (fraction of diagonal).\nEx: [0.45, 0.75]. 0.45 = vignette starts at center. 0.75 = corners only.",
    "quantize_depth_prob": "Probability of applying uniform bit depth reduction.\nUnlike posterize (per-channel rounding), quantize splits space into equal levels — simulates 6-bit/5-bit captures (old displays, cheap cameras).\n[+] Different from banding: no palette artifact, uniform quantization.",
    "quantize_depth_bits_range": "Target bit depth [Min, Max] bits per channel.\nEx: [4, 7]. 4 bits = 16 levels (strong). 7 bits = 128 levels (subtle).",
    "coupled_optical_prob": "Probability of applying the 'Cheap Optics' coupled cluster.\nDisc Blur + Vignette + Chromatic Aberration fire TOGETHER on a single probability roll.\nsr_degrade concept: cheap lens defects always co-occur — more realistic than independent probs.\n[+] Simulates a real cheap/old lens. [!] Disable individual degs to avoid double effect.",
    "coupled_vintage_prob": "Probability of applying the 'Vintage' coupled cluster.\nVHS + Banding + Film Grain fire TOGETHER.\nsr_degrade concept: on a real VHS tape, these 3 artifacts are inseparable.\n[+] Very realistic for VHS/analog capture datasets. [!] Disable 3 individually to avoid double effect.",

    # ================= ARCHITECTURE PARAMETERS =================
    # --- COMMON ---
    "window_size": "Attention window (Transformer).\n[+] 16/32: Sees wider, better for repeated patterns.\n[-] 8: Less VRAM, faster computation.",
    "num_feat": "Number of internal channels (Neurons).\n[+] 64/128: 'Smarter' model, slower.\n[-] 48: 'Light' model, fast.",
    "embed_dim": "Embedding dimension (Similar to num_feat).\nStandard: 180 (Heavy), 60 (Light).",
    "upscale": "Scale factor (fixed by your project).",
    "upsampling": "Scale factor (fixed by your project).",

    # --- OTHERS ---
    "block_num": "Number of attention blocks.",
    "flash_attn": "Flash Attention.\n[+] True: Massive acceleration.\n[-] False: Maximum compatibility.",
    "squeeze_factor": "Internal compression factor (HAT/DRCT).\nInfluences computation complexity.",
    "compress_ratio": "Compression ratio for attention.",
    "split_size": "Attention split (DAT/RGT).\nControls how the image is divided for processing.",
    "depth": "Network depth (Number of layers).\n[+] Deeper = Better quality, slower.",
    "depths": "Depth per stage (List).\nEx: [6, 6, 6, 6].",
    "n_blocks": "Number of processing blocks.",
    "expansion_ratio": "Feed-Forward Network (FFN) expansion factor.",
    "expansion_factor": "Channel expansion factor (Similar to above).",
    "use_ea": "Efficient Attention (VRAM optimization).",
    "use_dysample": "DySample Upscaling.\nMore modern than PixelShuffle, avoids checkerboard effect.",
    "unshuffle_mod": "PixelUnshuffle.\nReduces spatial size by increasing channels.",
    "img_size": "Internal image size for training (often equal to patch_size).",
    "norm": "Layer normalization (True/False).",
    "n_resgroups": "Residual groups (RCAN).",
    "n_resblocks": "Blocks per group (RCAN).",
    "reduction": "Channel reduction factor (RCAN).",
    "qkv_bias": "Bias for Query/Key/Value (Attention).",
    "drop_rate": "Dropout rate (Intentional forgetting to prevent overfitting).",
    "attn_drop_rate": "Attention dropout rate.",
    "drop_path_rate": "Path dropout rate (Stochastic Depth).",
    "ape": "Absolute Positional Encoding.",
    "patch_norm": "Patch normalization.",
    "mean_norm": "Mean normalization.",
    "d8": "Use of D8 (Internal Rotation/Flip).",
    "num_heads": "Number of attention heads (Multi-Head Attention).",
    "gc": "Growth Channel (DRCT).",
    "conv_scale": "Convolution scale.",
    "overlap_ratio": "Window overlap ratio.",
    "img_range": "Pixel value range (1.0 or 255.0).",
    "resi_connection": "Residual connection type (1conv, 3conv...).",
    "upsampler": (
        "Upscaling method for the generator:\n\n"
        "• dys / dysample (DySample) — Dynamically learned sampling points. "
        "Best overall quality for SPANPlus/SPAN/GFISRv2/FIGSR. ✅ Recommended.\n\n"
        "• pixelshuffle — Standard Pixel Shuffle with ICNR init. "
        "Good quality/speed balance.\n\n"
        "• pixelshuffledirect / ps — Simplified Pixel Shuffle without ICNR. "
        "Faster, slightly lower quality. Default on most architectures.\n\n"
        "• nearest+conv — Nearest-neighbor + conv. Fastest, for edge/mobile.\n\n"
        "• conv / lp — Simple conv (no real upsampling). SPANPlus/ESCRealM only, "
        "scale=1 only (restoration/denoising without upscale).\n\n"
        "• transpose+conv — Transposed convolution (deconvolution). Learns the upscaling directly, "
        "heavier than pixelshuffle, can produce checkerboard artifacts.\n\n"
        "• pa_up — Pixel Attention Upsampling: pixelshuffle + pixel-wise attention on the features "
        "before upscaling. Slightly slower, sharper fine details.\n\n"
        "• lda — Location-aware Dynamic Aggregation: position-aware dynamic feature aggregation, "
        "FIGSR-specific. More costly than dysample but more precise on lines/edges."
    ),
    "num_in_ch": "Number of input channels. 3 = RGB (standard). 1 = grayscale.",
    "num_out_ch": "Number of output channels. Must match num_in_ch. Standard: 3.",

    # --- DISCRIMINATORS ---
    "dims": "Layer dimensions (List).\nEx: [48, 96, 192]. Controls network size.",
    "blocks": "Number of blocks per stage (List).\nEx: [3, 3, 9, 3].",
    "attention": "Attention in the Discriminator (MetaGAN).\n[+] True: Better texture quality.\n[-] False: Much less VRAM used.",
    "head_dim": "Attention head dimension.",
    "segmentation_channels": "Channels for segmentation (EA2FPN).",
    "pyramid_channels": "Channels for feature pyramid (EA2FPN).",
    "use_sn": "Spectral Normalization.\nGAN stabilizer. Generally leave on True.",
    "use_sigmoid": "Uses Sigmoid activation at output (0-1).",
    "skip_connection": "Skip Connections for UNet.",
    "num_layers": "Number of layers (PatchGAN).",
    "act": (
        "Network's non-linear activation function:\n\n"
        "• lrelu (Leaky ReLU) — Standard, lets a bit of negative signal through (avoids dead neurons). "
        "Fast, good default.\n\n"
        "• relu — Clips all negative signal to 0. Simpler, can create dead neurons.\n\n"
        "• gelu — Smooth activation (used in transformers). Slightly heavier, "
        "often better convergence on attention-based archs.\n\n"
        "• silu (Swish) — Smooth like GELU, a bit cheaper. Good tradeoff."
    ),
    "category_size": "Category size (ATD).",
    "dw_size": "Depth-Wise kernel size.",
    "num_conv": "Number of convolutions (Compact).",
    "act_type": (
        "Activation type used in the convolution block (e.g. Compact/SRVGGNetCompact):\n\n"
        "• prelu — Parametric ReLU: the negative slope is learned during training. Default, "
        "slightly better quality than lrelu at near-zero cost.\n\n"
        "• relu — Clips all negative signal to 0. Simplest/fastest.\n\n"
        "• leaky_relu — Fixed (non-learned) negative slope, avoids dead neurons with no learning cost.\n\n"
        "• gelu — Smooth activation, a bit heavier, rarely needed on these lightweight archs."
    ),
    "split_size_0": "Split size dimension 0.",
    "split_size_1": "Split size dimension 1.",
    "pro": "Pro mode (CuGAN).",
    "nf": "Number of filters.",
    "num_head": "Number of heads.",
    "ITL_blocks": "ITL blocks (DITN).",
    "SAL_blocks": "SAL blocks (DITN).",
    "attn_type": (
        "Attention mechanism implementation:\n\n"
        "• sdpa (Scaled Dot-Product Attention) — Standard transformer attention, "
        "uses PyTorch's optimized kernel (fast, VRAM-efficient). Recommended.\n\n"
        "• linear — Linear attention (reduced complexity for long sequences), "
        "lighter on VRAM for large images but slightly less accurate."
    ),
    "hidden_rate": "Hidden rate.",
    "base_win_size": "Base window size.",
    "hier_win_ratios": "Hierarchical window ratios.",
    "interval_size": "Interval.",
    "n_feats": "Number of features.",
    "dilation": "Dilation.",
    "res_scale": "Residual scale.",
    "channels": "Channels.",
    "num_DFEB": "Number of DFEB blocks.",
    "im_feat": "Image features.",
    "attn_feat": "Attention features.",
    "kernel_size": "Kernel size.",
    "split_ratio": "Split ratio.",
    "lk_type": (
        "Large kernel decomposition type (PLKSR):\n\n"
        "• PLK — Partial Large Kernel: applies the large kernel to only part of the channels. "
        "Good speed/quality tradeoff, default.\n\n"
        "• SparsePLK — Sparse variant of PLK: even lighter compute, "
        "possible slight quality loss.\n\n"
        "• RectSparsePLK — Sparse version with rectangular (non-square) kernels: "
        "better captures directional structures (thin lines, edges)."
    ),
    "c_ratio": "C ratio.",
    "embed_dims": "Embedding dimensions.",
    "num_stages": "Number of stages.",
    "mlp_ratios": "MLP ratio.",
    "num_grow_ch": "Growth channels.",
    "feature_channels": "Number of internal channels in the network (model width).\n\nHigher value = wider network: better representation capacity, but heavier VRAM and slower to train.\n\nCommon values by architecture:\n• SPAN / SPANPlus standard: 48–52\n• SPANPlus light (_s): 32–48\n• CFSR / FlexNet: 64–96\n• MoESR / MoSRv2: 48–64\n\n[↑] Increase → better quality, +VRAM\n[↓] Reduce → faster, lighter model",
    "num_modules": "Number of modules.",

    # ================= SMoSR =================
    "smosr_dim": "Number of feature channels (network width).\n[+] Higher → better quality, +VRAM.\n[-] Lower → lighter and faster model.\nDefault: 48 (balance between lightness/quality, comparable to SPAN-S).",
    "heart_depths": "HEART — number of blocks in each residual group (one number per group).\n[+] More blocks → better quality, much slower and +VRAM.\nDefault: [6, 6, 6, 6, 6, 6] (official template). Same number of items as Num Heads.",
    "heart_num_heads": "HEART — attention heads per group (one number per group, same length as Depths).\nEmbed Dim must be divisible by each value.\nDefault: [6, 6, 6, 6, 6, 6].",
    "heart_window_size": "HEART — attention window size (pixels).\n[+] Larger → more context, +VRAM.\nRecommended LQ patch: a multiple of this value (template: 96 with 32).\nNOT stored in the model file: keep 32 so the model can be reused everywhere.\nDefault: 32.",
    "heart_attention_freq": "HEART — one attention layer every N blocks (the other blocks are convolutional).\n[-] 1 = attention everywhere → slower, +VRAM.\n[+] Higher → faster.\nDefault: 2.",
    "nerve_dim": "NERVE — number of feature channels (network width).\n[+] Higher → better quality, +VRAM.\nDefault: 64.",
    "nerve_n_blocks": "NERVE — number of residual blocks (depth).\n[+] More blocks → better quality, slower.\nDefault: 24.",
    "ucan_embed_dim": "UCAN combines window attention, Hedgehog linear attention, and large-kernel convolutions.\nNetwork width in channels, a multiple of 8 with the default heads. Default 48.",
    "ucan_depth": "Number of hybrid attention blocks per group. Defaults to 4 for UCAN and 6 for the UCAN-L preset.",
    "ucan_window": "Shared attention window side length in LQ pixels. Default 16. The separate SDPA block uses a 32-pixel window.",
    "ucan_conv_depth": "Number of large-kernel convolution blocks per group. Default 5.",
    "ucan_mlp_ratio": "Ratio of SGFN hidden width to network width. The integer hidden channel count must be even. Default 1.",
    "ucan_checkpoint": "Recompute attention blocks during backpropagation to reduce training VRAM at the cost of extra compute.",
    "spanv2_width": "XiaomiMM’s SPANV2 combines learned 1×1 convolutional attention with a near-pixel upsampling branch. Default width: 32 for SPANV2, 48 for SPANV2-F48.",
    "spanv2_bias": "Enables biases in the backbone and head convolutions. The NTIRE weights use false.",
    "dwmamba_width": "WMESR’s DWMamba uses Haar wavelets to split low frequencies (Mamba) from high frequencies (CNN), then shares features across branches. The width must be divisible by every head count.",
    "dwmamba_depths": "Number of blocks per group, in the same order as the head counts. Default: [2, 2, 2, 2].",
    "dwmamba_heads": "Number of attention heads per group. Default: [4, 4, 4, 4].",
    "dwmamba_state": "Size of the recurrent state in the Mamba scan. Default: 8.",
    "dwmamba_window": "Attention window side length in pixels of the low-frequency band. The model pads the LQ input to a multiple of twice this size. Default: 16.",
    "dwmamba_rank": "Factorization rank of the prompt dictionary used by the scan. Default: 32.",
    "dwmamba_tokens": "Number of learned prompts the router can select from at each position. Default: 64.",
    "dwmamba_kernel": "Odd convolution kernel size in the feed-forward blocks. Default: 5.",
    "dwmamba_ratio": "Internal width expansion factor for the scan and feed-forward blocks. Default: 2.",
    "dwmamba_upsampler": "Reconstruction head. Direct PixelShuffle is the NTIRE setting. Staged PixelShuffle accepts ×1, ×3 and powers of two. nearest+conv is for ×4 and conv for ×1.",
    "dwmamba_residual": "Number of convolutions on the backbone residual connection. NTIRE default: 1conv.",
    "wiresr_dim": "WireSR — network width (channels).\n[+] Higher → better quality, +VRAM. The 1x_Wired model uses 96.\nDefault: 64.",
    "wiresr_n_blocks": "WireSR — number of WireBlocks (depth). 1x_Wired: 32.\nDefault: 24.",
    "wiresr_stripe": "WireSR — length of the horizontal/vertical stripe convolutions (long thin lines).\n[+] Longer → follows long lines better, slower.\nDefault: 61.",
    "wiresr_diag": "WireSR — size of the diagonal convolutions (slanted lines, aliasing). 1x_Wired: 21.\nDefault: 17.",
    "wiresr_attn_every": "WireSR — one channel attention every N blocks (0 = never). 1x_Wired: 4.\nDefault: 5.",
    "fdat_rd_unshuffle": "FDAT-RD — pixel-unshuffle input for scales 1-2: the network works on a 2× smaller image (much faster).\nAuthor's recipe: true at 2x, with an LQ patch of 120.\nLQ patch: a multiple of 60 with unshuffle at 2x (else of 30), e.g. 60 or 120, not 64/96/128. Otherwise the model leaves a dark line on the bottom/right edge outside the app (chaiNNer, ONNX) on sizes that are multiples of 60 (720×480, 1920×1080).\nDefault: true.",
    "fdat_rd_groups": "FDAT-RD — number of residual groups.\nMore = more capacity, slower.\nSmall/Medium: 4, Large: 6.",
    "fdat_rd_depth": "FDAT-RD — repetitions of the spatial → channel → dictionary pattern per group (2 → 6 blocks).\nDefault: 2.",
    "fdat_rd_dict": "FDAT-RD — size of the learned dictionary of structures (lines, eyes, hair) every pixel can query.\nA multiple of 32 is recommended.\nSmall 64, Medium 128, Large 256.",
    "fdat_rd_checkpoint": "FDAT-RD — gradient checkpointing: recompute instead of storing, to cut training VRAM a lot (slower).\nUseful for big patches or the Large preset. No effect at inference.\nDefault: false.",
    "fdat_rd3_stem": "FDAT-RD3 (2×) — resize enlarges the input by 2×, then applies 4× pixel unshuffle. Unshuffle applies 2× pixel unshuffle directly and can load compatible 2× FDAT-RD weights. Both stems run the body at half the LQ resolution.\nUse an LQ patch divisible by 60 to avoid padding. Author’s recipes use 120 for L1 and 240 for GAN.",
    "fdat_rd3_resize": "Fixed resampling kernel for the resize stem. The author’s L1 and GAN recipes use Mitchell (bicubic B = C = 1/3).",
    "fdat_rd3_groups": "Number of residual groups. Small and Medium use 4, Large uses 6. Every group follows the same block pattern.",
    "fdat_rd3_depth": "Number of spatial → channel → dictionary repetitions per group. A value of 2 gives 6 blocks per group.",
    "fdat_rd3_dict": "Number of learned dictionary tokens that each pixel can query. Small uses 64, Medium 128, and Large 256.",
    "fdat_rd3_checkpoint": "Recomputes blocks during backpropagation to reduce training VRAM at the cost of additional compute. Off by default.",
    "tfdatv2_depth": "TFDAT v2 — blocks per group and per type (spatial + channel): 3 → 6 blocks per group.\nMore = better quality, slower.\nDefault: 3 (2x_bndl_animefilm_v3).",
    "tfdatv2_flow": "TFDAT v2 — width of the pyramid optical-flow net (first level channels; ×2 and ×3 at the next levels).\nAligns the neighbour frames onto the centre frame.\nDefault: 32.",
    "motsr_stage": "MoTSR — which part of the network is trained.\n• joint: the whole network (safe choice, also without a pretrain).\n• bootstrap: only the temporal fusion and recurrent feedback; the image body is frozen. Use with a MoSRv2 2x pretrain (Pretrain Model field), otherwise the body stays random.\n• partial: + the last N blocks and the head (see Unfrozen blocks).\nAuthor's recipe: bootstrap → partial → joint, each time resuming from the previous model as pretrain.\nDefault: joint.",
    "motsr_unfreeze": "MoTSR — number of last blocks trained in the \"partial\" stage. Ignored in joint/bootstrap.\nDefault: 6.",
    "motsr_dim": "MoTSR — width of the MoSRv2 body. Must match the MoSRv2 pretrain you use.\nDefault: 64.",
    "motsr_n_block": "MoTSR — number of MoSRv2 body blocks. Must match the MoSRv2 pretrain you use.\nDefault: 24.",
    "motsr_temporal_dim": "MoTSR — channels of the 5-frame temporal fusion.\n[+] Higher → more temporal capacity, +VRAM.\nDefault: 32.",
    "motsr_feedback_dim": "MoTSR — channels of the 2 recurrent feedback branches (previous frames' outputs).\nDefault: 32.",
    "smosr_n_mb": "Number of intermediate Self-Modulation Blocks (SMB).\nEach block applies SiLU-based self-modulation on features.\n[+] Higher → better representation capacity, slight VRAM increase.\n[-] Lower → faster model.\nDefault: 3 (recommended by the author).",
    "smosr_rep": "Convolution reparameterization (Rep).\nWith Rep=True: multiple branches are used during training and fused into a single standard conv at export.\n[+] Slightly improves quality with no inference cost.\n[!] Use the same mode (True/False) throughout training — do not mix checkpoints.",
    "smosr_upsampler_mid_dim": "Intermediate dimension of the upsampling module.\nOnly used for certain upsamplers (pixelshuffle, pa_up, dysample).\nHigher = better reconstruction, slightly heavier.\nDefault: 32.",

    # ================= SpanC =================
    "spanc_scale_list": "List of simultaneously supported upscaling factors.\nEx: '(2, 3, 4)' trains a single model handling all 3 scales.\n[!] Include all desired scales at model creation — cannot be changed on an existing checkpoint.\nDefault: (2, 4).",
    "spanc_eval_base_scale": "Base scale used during inference.\nMust be included in scale_list.\nOutput is always computed relative to this scale.\nDefault: 2.",
    "spanc_implicit_dim": "Dimension of the IGConv (Implicit Grid Convolution) network.\nControls the capacity of the adaptive multi-scale upscale module.\n[+] Higher → better kernel interpolation.\n[-] Higher → +VRAM, +time.\nDefault: 256.",
    "spanc_latent_layers": "Number of latent network layers in IGConv.\nHigher = better multi-scale kernel interpolation.\nDefault: 4.",

    # ================= CATANet =================
    "catanet_dim": "Feature dimension (network width).\nHigher → better quality, +VRAM.\nDefault: 40.",
    "catanet_block_num": "Number of stacked TAB (Token Aggregation Block) + LRSA blocks.\nControls network depth.\n[+] Higher → more capacity.\n[-] Higher → +VRAM, +time.\nDefault: 8.",
    "catanet_qk_dim": "Dimension of Query/Key projections in attention.\nAffects the richness of attention features.\nDefault: 36.",
    "catanet_mlp_dim": "MLP dimension in attention blocks.\nDefault: 96.",
    "catanet_heads": "Number of multi-head attention heads.\nMore heads = more diverse attention.\nDefault: 4.",

    # ================= GFISRv2 =================
    "gfisrv2_dim": "Internal feature dimension of the network.\nHigher = better quality, heavier VRAM.\nDefault: 48.",
    "gfisrv2_n_blocks": "Number of GatedCNNBlocks in the network body.\nEach block is a GatedCNN with shifted convolutions.\n[+] More blocks → better reconstruction.\n[-] Slower, +VRAM.\nDefault: 24.",
    "gfisrv2_expansion_ratio": "Channel expansion ratio in Gated blocks.\nEx: 2.667 (8/3) → intermediate width = dim × 2.667.\nHigher = wider, better capacity, +VRAM.\nDefault: 2.667 (8/3).",
    "gfisrv2_mid_dim": "Intermediate dimension of the upsampling module.\nUsed for pixelshuffle and dysample modes.\nDefault: 32.",
    # ================= FIGSR =================
    "figsr_dim": "Internal feature dimension (network width).\nHigher = better quality, heavier VRAM.\nDefault: 48.",
    "figsr_n_blocks": "Number of GatedCNNBlocks (Fourier-Inception-Gated body).\nSplit into two halves around a Fourier unit.\n[+] More blocks → better reconstruction.\n[-] Slower, +VRAM.\nDefault: 24.",
    "figsr_expansion_ratio": "Channel expansion ratio in Gated blocks.\nEx: 2.667 (8/3) → intermediate width = dim × 2.667.\nHigher = wider, better capacity, +VRAM.\nDefault: 2.667 (8/3).",
    "figsr_mid_dim": "Intermediate dimension of the upsampling module.\nUsed for pixelshuffle and dysample.\nDefault: 32.",
    "figsr_gc": "Number of channel groups in Gated convolutions.\nDivides channels into independent groups (grouped conv).\n[+] Higher = more feature diversity, slightly +VRAM.\n[-] Must evenly divide 'Dim'.\nDefault: 8.",
    "figsr_square_kernel_size": "Square kernel size in GatedCNN blocks.\nCaptures local spatial structures (textures, edges).\n[+] Larger kernel → wider spatial context.\n[-] +VRAM, slightly slower.\nDefault: 13.",
    "figsr_band_kernel_size": "Band (directional) kernel size in GatedCNN blocks.\nCaptures linear structures and directional frequencies.\n→ Critical for micro-lines and debanding.\n[+] Larger kernel → better frequency band capture.\nDefault: 17.",
    # ================= AetherNet =================
    "aether_mlp_ratio": "FFN expansion ratio (GatedConvFFN).\nControls intermediate width: hidden = dim × mlp_ratio.\n[+] Higher (e.g. 2.0): Better representation capacity.\n[-] Slower, slightly +VRAM.\n[i] Channels (embed_dim) and depths are fixed per selected variant.\nDefault: 1.5",
    # ================= Spectral Discriminator (DualFormer) =================
    "spectral_disc_patch_size": "Size of the patches the FFT is computed on (spectrum_transform).\nThe image is split into square patch_size×patch_size patches; batch H and W must be divisible by this value.\n[+] Larger patch: richer low-frequency spectrum, fewer patches → slightly faster.\n[-] Smaller patch: more sensitive to local high-frequency noise, more patches → slightly slower.\nDefault (paper): 32.",
    "spectral_disc_spec_type": "Type of spectrum extracted via FFT.\n* power: |F|² (power spectrum, paper default).\n* magnitude: |F| (amplitude).\n* full: magnitude + phase concatenated (doubles the discriminator's input channels).",
    "spectral_disc_reduction": "Channel reduction before/after the FFT.\n* none: keeps the 3 RGB channels separate.\n* gray: converts to luma (0.299R+0.587G+0.114B) before the FFT.\n* mean: averages the per-channel spectra after the FFT (1 output channel).",
    "spectral_disc_window": "Window applied to each patch before the FFT (reduces edge/spectral-leakage artifacts).\n* none: no windowing (default).\n* hann: 2D Hann window.",
    "spectral_disc_scale": "Power-spectrum scaling (only used when Spec Type = power).\n* linear: raw |F|² values.\n* log: compresses the dynamic range (useful when a few frequencies visually dominate the rest).",
    "spectral_disc_fix_normalize": "Min-max normalization of the spectrum.\n* false (per-sample within the batch): each batch image is normalized separately — default.\n* true (per-batch): a single min-max normalization across the whole batch.",
    "spectral_disc_pool": "Adaptive pooling before the classification head (reduces to a fixed 4×4 grid, accepts any input size).\n* avg: average (default, more stable).\n* max: maximum (more sensitive to local peaks).",
    # ================= Projected GAN Discriminator =================
    "projected_disc_cout": "Channel width (filter count) of the cross-channel/cross-scale (CCM/CSM) projection convs.\nIgnored if Proj Type = none (no projection).\n[+] Higher: more capable projection head, +VRAM/+slower.\n[-] Lower: lighter.\nDefault (paper): 64.",
    "projected_disc_expand": "Grows the projection channel width across the backbone's 4 scales (cout, 2x cout, 4x cout, 8x cout) instead of a flat width everywhere.\nIgnored if Proj Type = none.\n* true: per-scale growth (paper default -- the deepest/4th scale gets the most channels).\n* false: fixed cout width at every scale (lighter).",
    "projected_disc_proj_type": "Projection mode applied to the frozen backbone's extracted features.\n* none: raw backbone features fed straight to the classification head (fastest, weakest).\n* ccm: Cross-Channel Mixing -- a 1x1 conv per scale mixes/reduces channels before the head.\n* csm: Cross-Scale Mixing (paper default, empirically strongest) -- adds a top-down feature-pyramid fusion on top of CCM, blending information between neighboring scales.",
    "projected_disc_num_discs": "How many of the backbone's 4 scales (out of the available 4) each get their own mini-discriminator.\n1 = deepest/most semantic scale only.\n4 = all 4 scales supervised (this port's default -- the paper's own example configs often use 3, but 4 is the architecture's supported maximum).\n[+] More scales: judges at multiple detail levels, +VRAM/+slower.\n[-] Fewer scales: lighter, less signal.",
    "projected_disc_separable": "Replaces the classification head's standard downsampling convs with depthwise-separable convs + average pooling -- the paper's lightweight variant.\n* false: standard convs (default, more capacity).\n* true: separable convs (fewer params/VRAM, slightly less expressive).",
    "projected_disc_patch": "PatchGAN-style classification head: stops downsampling earlier per scale, keeping a more local receptive field per spatial position instead of collapsing to a single global decision per scale.\n* false: global per-scale decision (paper default).\n* true: local PatchGAN-style decisions (closer to classic SR PatchGAN discriminators).",
    "projected_disc_use_diffaug": "Applies the paper's Differentiable Augmentation (random brightness/saturation/contrast + translation + cutout) to the image BEFORE the backbone.\nData-efficient GAN training trick (Zhao et al.) that limits discriminator overfitting on small datasets.\n* true: enabled (paper default).\n* false: disabled.",
    "projected_disc_interp224": "Resizes the input to 224x224 before feeding the frozen backbone (the backbone's/paper's native resolution).\n* true: enabled (paper default -- recommended, the frozen ImageNet backbone was trained at this scale).\n* false: disabled -- risks feeding the frozen backbone out-of-distribution input sizes (never seen during ImageNet training).",
    "projected_disc_pretrained_backbone": "Loads the backbone's ImageNet-pretrained weights (downloaded via timm on first launch, ~15-20 MB, requires internet the first time, then cached).\n⚠ Disabling this defeats the entire point of Projected GAN (the pretrained prior IS the paper's mechanism) -- exposed only for offline/CI testing, never recommended for real training.\nDefault: true.",
}


def get_tooltip(key: str, default: str = "") -> str:
    """Return tooltip in active language (FR or EN). Currently unreachable — not called
    anywhere in the repo — but fixed anyway so a future caller doesn't inherit a stale
    bug: this only ever read the legacy src.core.translations system, never synced with
    qt_ui.i18n (the same drift already found and fixed in get_arch_families(), and in
    compute_estimator.py/wizard_advanced.py which both already prefer qt_ui.i18n with
    this exact fallback order) (2026-09-17)."""
    try:
        from qt_ui.i18n import get_lang
        if get_lang() == "en":
            return TOOLTIPS_EN.get(key, TOOLTIPS.get(key, default))
        return TOOLTIPS.get(key, default)
    except Exception:
        pass
    try:
        from src.core.translations import get_translator
        tr = get_translator()
        if tr and getattr(tr, 'language', 'fr') == 'en':
            return TOOLTIPS_EN.get(key, TOOLTIPS.get(key, default))
    except Exception:
        pass
    return TOOLTIPS.get(key, default)


# ── Tooltips added in the v2.6 translation audit: tip_keys referenced by the field
# tables below that had no text in either language (MambaIR/v2, a few NeoSR fields,
# discriminator params). ─────────────────────────────────────────────────────────
TOOLTIPS.update({
    "lsm_embed_dim": "LSM — largeur des blocs à attention locale et modulation sémantique.\nLargeur paire d'au moins 32. La moitié doit être divisible par le nombre de têtes par branche.\n[+] Une largeur supérieure augmente la VRAM et le temps de calcul.",
    "lsm_depth": "Nombre de blocs par groupe résiduel, avec au moins deux blocs par groupe.\nChaque groupe alterne attention et LRU. Faites correspondre la longueur de la liste des têtes.",
    "lsm_num_heads": "Nombre nominal de têtes par groupe. Chacune des deux branches utilise la moitié, arrondie à l'entier inférieur.\nLes presets classiques reprennent la valeur nominale 5 du YAML officiel.",
    "lsm_d_state": "Largeur de l'état récurrent. Le dictionnaire contient quatre jetons sémantiques par canal d'état.",
    "lsm_mlp_ratio": "Facteur d'expansion du MLP. Sa largeur interne est la partie entière du produit largeur × facteur.",
    "lsm_split_size": "Dimensions des fenêtres d'attention, du côté court au côté long.\nL'image est complétée pour que les deux branches puissent former leurs fenêtres.",
    "lsm_resi_connection": "Convolution résiduelle après chaque groupe et en fin de tronc.\n3conv utilise un goulot d'étranglement pour réduire le nombre de paramètres.",
    "bias": "Ajoute un terme de biais aux convolutions de l'arch.\nGénéralement sans effet visible ; garder la valeur par défaut de l'arch (ses poids pré-entraînés en dépendent).",
    "res_num": "ASID — nombre de blocs résiduels par étage.\nPlus = plus de capacité, plus lent et plus de VRAM.\nDéfaut : 3.",
    "ffn_scale": "Facteur d'expansion du bloc feed-forward (largeur interne = dim × facteur).\nPlus = plus de capacité, plus lent.\nDéfaut : 2.0.",
    "num_frames": "Nombre de frames lues par prédiction (frame centrale + voisines). Impair.\nDoit être égal au clip_size du dataset séquence.\nDéfaut : 5.",
    "mambair_embed_dim": "MambaIR — largeur du réseau (canaux).\nPlus = meilleure qualité, beaucoup plus de VRAM (le scan SSM est gourmand).\nDéfaut : 96.",
    "mambair_depths": "MambaIR — nombre de blocs par groupe, une valeur par groupe (ex. [6, 6, 6, 6]).\nPlus de groupes/blocs = plus de qualité, plus lent.",
    "mambair_d_state": "MambaIR — taille de l'état interne du scan SSM (mémoire à long terme du balayage).\nPlus = contexte plus riche, plus de VRAM.\nDéfaut : 16.",
    "mambair_mlp_ratio": "MambaIR — expansion du MLP de chaque bloc.\nDéfaut : 2.0.",
    "mambair_upsampler": "MambaIR — méthode d'agrandissement finale.\n• pixelshuffle : qualité (défaut).\n• pixelshuffledirect : léger/rapide.\n• nearest+conv : évite les motifs en damier.",
    "mambair_resi": "MambaIR — convolution en fin de groupe résiduel.\n• 1conv : une conv 3x3 (défaut).\n• 3conv : trois convs, plus léger en paramètres.",
    "mambairv2_embed_dim": "MambaIRv2 — largeur du réseau. Doit être un multiple de num_heads.\nDéfaut : 48 (light).",
    "mambairv2_depths": "MambaIRv2 — nombre de blocs par groupe, une valeur par groupe (ex. [5, 5, 5, 5]).",
    "mambairv2_num_heads": "MambaIRv2 — têtes d'attention par groupe (ex. [4, 4, 4, 4]). embed_dim doit en être un multiple.",
    "mambairv2_d_state": "MambaIRv2 — taille de l'état du scan SSM.\nDéfaut : 8.",
    "mambairv2_window": "MambaIRv2 — taille des fenêtres d'attention.\nLe patch d'entraînement doit en être un multiple.\nDéfaut : 16.",
    "mambairv2_inner_rank": "MambaIRv2 — rang interne de la projection des prompts (attention à l'état).\nDéfaut : 32.",
    "mambairv2_num_tokens": "MambaIRv2 — nombre de tokens de prompt appris (contexte non causal du scan).\nDéfaut : 64.",
    "mambairv2_convffn_kernel": "MambaIRv2 — taille du noyau de la convolution du ConvFFN.\nDéfaut : 5.",
    "mambairv2_mlp_ratio": "MambaIRv2 — expansion du feed-forward.\nDéfaut : 1.5.",
    "mambairv2_upsampler": "MambaIRv2 — méthode d'agrandissement finale.\n• pixelshuffledirect : léger (défaut des variantes light).\n• pixelshuffle : qualité.\n• nearest+conv : évite le damier.",
    "mambairv2_resi": "MambaIRv2 — convolution en fin de groupe résiduel (1conv / 3conv).\nDéfaut : 1conv.",
    "class_num": "EA2FPN — nombre de cartes de sortie du discriminateur (classes de la tête de segmentation).\nDéfaut : 6. Garder la valeur du template.",
    "downs": "MetaGAN2 — facteurs de réduction de chaque étage du discriminateur (ex. [4, 2, 2, 2]).\nLeur produit fixe la taille du champ de vision.",
    "num_d": "Multi-scale PatchGAN — nombre de discriminateurs, chacun sur l'image réduite d'un facteur 2 de plus.\nPlus = juge aussi la structure globale, plus de VRAM.\nDéfaut : 3.",
    "input_size": "VGG-style — taille d'image attendue par le discriminateur (128 ou 256).\nDoit être égale à la taille du patch HR (patch LQ × scale).",
})
TOOLTIPS_EN.update({
    "lsm_embed_dim": "LSM — width of the local attention and semantic modulation blocks.\nUse an even width of at least 32. Half the width must be divisible by the number of heads per branch.\n[+] A wider model uses more VRAM and computation.",
    "lsm_depth": "Blocks per residual group, with at least two blocks per group.\nEach group alternates attention and LRU. Match the length of the head-count list.",
    "lsm_num_heads": "Nominal head count per group. Each of the two branches uses half, rounded down.\nThe classical presets keep the official YAML's nominal count of 5.",
    "lsm_d_state": "Width of the recurrent state. The dictionary has four semantic tokens per state channel.",
    "lsm_mlp_ratio": "MLP expansion factor. The hidden width is the integer part of width × factor.",
    "lsm_split_size": "Attention window dimensions, shortest side first.\nThe model pads the image so both branches can form their windows.",
    "lsm_resi_connection": "Residual convolution after each group and at the end of the trunk.\n3conv uses a bottleneck to reduce the parameter count.",
    "bias": "Adds a bias term to the arch's convolutions.\nUsually no visible effect; keep the arch default (its pretrained weights depend on it).",
    "res_num": "ASID — residual blocks per stage.\nMore = more capacity, slower, more VRAM.\nDefault: 3.",
    "ffn_scale": "Expansion factor of the feed-forward block (inner width = dim × factor).\nMore = more capacity, slower.\nDefault: 2.0.",
    "num_frames": "Frames read per prediction (centre frame + neighbours). Odd.\nMust equal the sequence dataset's clip_size.\nDefault: 5.",
    "mambair_embed_dim": "MambaIR — network width (channels).\nMore = better quality, much more VRAM (the SSM scan is memory-hungry).\nDefault: 96.",
    "mambair_depths": "MambaIR — blocks per group, one value per group (e.g. [6, 6, 6, 6]).\nMore groups/blocks = more quality, slower.",
    "mambair_d_state": "MambaIR — size of the SSM scan's internal state (long-range memory of the scan).\nMore = richer context, more VRAM.\nDefault: 16.",
    "mambair_mlp_ratio": "MambaIR — expansion of each block's MLP.\nDefault: 2.0.",
    "mambair_upsampler": "MambaIR — final upscaling method.\n• pixelshuffle: quality (default).\n• pixelshuffledirect: light/fast.\n• nearest+conv: avoids checkerboard patterns.",
    "mambair_resi": "MambaIR — convolution at the end of each residual group.\n• 1conv: one 3x3 conv (default).\n• 3conv: three convs, fewer parameters.",
    "mambairv2_embed_dim": "MambaIRv2 — network width. Must be a multiple of num_heads.\nDefault: 48 (light).",
    "mambairv2_depths": "MambaIRv2 — blocks per group, one value per group (e.g. [5, 5, 5, 5]).",
    "mambairv2_num_heads": "MambaIRv2 — attention heads per group (e.g. [4, 4, 4, 4]). embed_dim must be a multiple.",
    "mambairv2_d_state": "MambaIRv2 — SSM scan state size.\nDefault: 8.",
    "mambairv2_window": "MambaIRv2 — attention window size.\nThe training patch must be a multiple of it.\nDefault: 16.",
    "mambairv2_inner_rank": "MambaIRv2 — inner rank of the prompt projection (attentive state space).\nDefault: 32.",
    "mambairv2_num_tokens": "MambaIRv2 — number of learned prompt tokens (non-causal context for the scan).\nDefault: 64.",
    "mambairv2_convffn_kernel": "MambaIRv2 — kernel size of the ConvFFN convolution.\nDefault: 5.",
    "mambairv2_mlp_ratio": "MambaIRv2 — feed-forward expansion.\nDefault: 1.5.",
    "mambairv2_upsampler": "MambaIRv2 — final upscaling method.\n• pixelshuffledirect: light (default of the light variants).\n• pixelshuffle: quality.\n• nearest+conv: avoids checkerboard.",
    "mambairv2_resi": "MambaIRv2 — convolution at the end of each residual group (1conv / 3conv).\nDefault: 1conv.",
    "class_num": "EA2FPN — number of discriminator output maps (classes of its segmentation head).\nDefault: 6. Keep the template value.",
    "downs": "MetaGAN2 — downsampling factor of each discriminator stage (e.g. [4, 2, 2, 2]).\nTheir product sets the receptive field.",
    "num_d": "Multi-scale PatchGAN — number of discriminators, each on the image downscaled by one more factor 2.\nMore = also judges global structure, more VRAM.\nDefault: 3.",
    "input_size": "VGG-style — image size the discriminator expects (128 or 256).\nMust equal the HR patch size (LQ patch × scale).",
})


# --- PARAMÈTRES DYNAMIQUES GÉNÉRATEURS (NEOSR) ---
ARCH_FIELDS = {
    "omnisr": [
        {"label": "Window Size", "key": "window_size", "default": 8, "tip_key": "window_size"},
        {"label": "Num Feat", "key": "num_feat", "default": 64, "tip_key": "num_feat"},
        {"label": "Upsampling", "key": "upsampling", "default": 4, "tip_key": "upscale"},
    ],
    "asid": [
        {"label": "Num Feat", "key": "num_feat", "default": 48, "tip_key": "num_feat"},
        {"label": "Res Num", "key": "res_num", "default": 3, "tip_key": "res_num"},
        {"label": "Block Num", "key": "block_num", "default": 1, "tip_key": "block_num"},
        {"label": "Window Size", "key": "window_size", "default": 8, "tip_key": "window_size"},
        {"label": "Flash Attn", "key": "flash_attn", "default": "true", "tip_key": "flash_attn"},
        {"label": "D8", "key": "d8", "default": "false", "tip_key": "d8"},
        {"label": "Bias", "key": "bias", "default": "true", "tip_key": "bias"},
        {"label": "Drop", "key": "drop", "default": 0.0, "tip_key": "drop_rate"},
    ],
    "catanet": [
        {"label": "Dim", "key": "dim", "default": 40, "tip_key": "catanet_dim"},
        {"label": "Block Num", "key": "block_num", "default": 8, "tip_key": "catanet_block_num"},
        {"label": "QK Dim", "key": "qk_dim", "default": 36, "tip_key": "catanet_qk_dim"},
        {"label": "MLP Dim", "key": "mlp_dim", "default": 96, "tip_key": "catanet_mlp_dim"},
        {"label": "Heads", "key": "heads", "default": 4, "tip_key": "catanet_heads"},
    ],
    "atd": [
        {"label": "Img Size", "key": "img_size", "default": 96, "tip_key": "img_size"},
        {"label": "Embed Dim", "key": "embed_dim", "default": 210, "tip_key": "embed_dim"},
        {"label": "Window Size", "key": "window_size", "default": 16, "tip_key": "window_size"},
        {"label": "Norm", "key": "norm", "default": "false", "tip_key": "norm"},
        {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]", "tip_key": "depths"},
        {"label": "Num Heads", "key": "num_heads", "default": "[6, 6, 6, 6, 6, 6]", "tip_key": "num_heads"},
        {"label": "Category Size", "key": "category_size", "default": 256, "tip_key": "category_size"},
        {"label": "QKV Bias", "key": "qkv_bias", "default": "true", "tip_key": "qkv_bias"},
        {"label": "Patch Norm", "key": "patch_norm", "default": "true", "tip_key": "patch_norm"},
    ],
    "cfsr": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 48, "tip_key": "embed_dim"},
        {"label": "DW Size", "key": "dw_size", "default": 9, "tip_key": "dw_size"},
        {"label": "Depths", "key": "depths", "default": "[6, 6]", "tip_key": "depths"},
        {"label": "Mean Norm", "key": "mean_norm", "default": "false", "tip_key": "mean_norm"},
        {"label": "Upsampler", "key": "upsampler", "default": "pixelshuffledirect", "tip_key": "upsampler",
         "type": "combobox", "choices": ["pixelshuffledirect", "pixelshuffle", "dys", "nearest+conv"]},
    ],
    "compact": [
        {"label": "Num Feat", "key": "num_feat", "default": 64, "tip_key": "num_feat"},
        {"label": "Num Conv", "key": "num_conv", "default": 16, "tip_key": "num_conv"},
        {"label": "Act Type", "key": "act_type", "default": "prelu", "tip_key": "act_type",
         "type": "combobox", "choices": ["prelu", "relu", "leaky_relu", "gelu"]},
    ],
    "craft": [
        {"label": "Window Size", "key": "window_size", "default": 16, "tip_key": "window_size"},
        {"label": "Embed Dim", "key": "embed_dim", "default": 48, "tip_key": "embed_dim"},
        {"label": "Split Size 0", "key": "split_size_0", "default": 4, "tip_key": "split_size_0"},
        {"label": "Split Size 1", "key": "split_size_1", "default": 16, "tip_key": "split_size_1"},
        {"label": "Depths", "key": "depths", "default": "[2, 2, 2, 2]", "tip_key": "depths"},
        {"label": "Num Heads", "key": "num_heads", "default": "[6, 6, 6, 6]", "tip_key": "num_heads"},
        {"label": "Flash Attn", "key": "flash_attn", "default": "true", "tip_key": "flash_attn"},
        {"label": "QKV Bias", "key": "qkv_bias", "default": "true", "tip_key": "qkv_bias"},
    ],
    "cugan": [
        {"label": "Pro", "key": "pro", "default": "true", "tip_key": "pro"},
    ],
    "dat": [
        {"label": "Upscale", "key": "upscale", "default": 4, "tip_key": "upscale"},
        {"label": "Img Size", "key": "img_size", "default": 64, "tip_key": "img_size"},
        {"label": "Embed Dim", "key": "embed_dim", "default": 180, "tip_key": "embed_dim"},
        {"label": "Split Size", "key": "split_size", "default": "[2, 4]", "tip_key": "split_size"},
        {"label": "Depth", "key": "depth", "default": "[2, 2, 2, 2]", "tip_key": "depths"},
        {"label": "Expansion", "key": "expansion_factor", "default": 4, "tip_key": "expansion_ratio"},
        {"label": "QKV Bias", "key": "qkv_bias", "default": "true", "tip_key": "qkv_bias"},
        {"label": "Drop Rate", "key": "drop_rate", "default": 0.0, "tip_key": "drop_rate"},
        {"label": "Attn Drop", "key": "attn_drop_rate", "default": 0.0, "tip_key": "attn_drop_rate"},
        {"label": "Drop Path", "key": "drop_path_rate", "default": 0.1, "tip_key": "drop_path_rate"},
    ],
    "dct": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 80, "tip_key": "embed_dim"},
        {"label": "Depth", "key": "depth", "default": "[20]", "tip_key": "depth"},
        {"label": "Num Heads", "key": "num_heads", "default": "[8]", "tip_key": "num_heads"},
        {"label": "Expansion", "key": "expansion_factor", "default": 4.0, "tip_key": "expansion_ratio"},
        {"label": "QKV Bias", "key": "qkv_bias", "default": "true", "tip_key": "qkv_bias"},
        {"label": "Drop Rate", "key": "drop_rate", "default": 0.0, "tip_key": "drop_rate"},
        {"label": "Attn Drop", "key": "attn_drop_rate", "default": 0.0, "tip_key": "attn_drop_rate"},
    ],
    "dctlsa": [
        {"label": "NF", "key": "nf", "default": 55, "tip_key": "nf"},
        {"label": "Num Modules", "key": "num_modules", "default": 6, "tip_key": "num_modules"},
        {"label": "Num Head", "key": "num_head", "default": 5, "tip_key": "num_head"},
    ],
    "ditn": [
        {"label": "Dim", "key": "dim", "default": 60, "tip_key": "embed_dim"},
        {"label": "ITL Blocks", "key": "ITL_blocks", "default": 4, "tip_key": "ITL_blocks"},
        {"label": "SAL Blocks", "key": "SAL_blocks", "default": 4, "tip_key": "SAL_blocks"},
        {"label": "Patch Size", "key": "patch_size", "default": 8, "tip_key": "patch_size"},
        {"label": "Bias", "key": "bias", "default": "false", "tip_key": "bias"},
    ],
    "drct": [
        {"label": "Window Size", "key": "window_size", "default": 16, "tip_key": "window_size"},
        {"label": "Embed Dim", "key": "embed_dim", "default": 180, "tip_key": "embed_dim"},
        {"label": "Compress", "key": "compress_ratio", "default": 3, "tip_key": "compress_ratio"},
        {"label": "Squeeze", "key": "squeeze_factor", "default": 30, "tip_key": "squeeze_factor"},
        {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]", "tip_key": "depths"},
        {"label": "Num Heads", "key": "num_heads", "default": "[6, 6, 6, 6, 6, 6]", "tip_key": "num_heads"},
        {"label": "GC", "key": "gc", "default": 32, "tip_key": "gc"},
        {"label": "Conv Scale", "key": "conv_scale", "default": 0.01, "tip_key": "conv_scale"},
    ],
    "esc": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "embed_dim"},
        {"label": "N Blocks", "key": "n_blocks", "default": 5, "tip_key": "n_blocks"},
        {"label": "Window Size", "key": "window_size", "default": 32, "tip_key": "window_size"},
        {"label": "Attn Type", "key": "attn_type", "default": "sdpa", "tip_key": "attn_type",
         "type": "combobox", "choices": ["sdpa", "linear"]},
        {"label": "Dysample", "key": "use_dysample", "default": "true", "tip_key": "use_dysample"},
        {"label": "Exp Ratio", "key": "exp_ratio", "default": 1.25, "tip_key": "expansion_ratio"},
    ],
    "flexnet": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "embed_dim"},
        {"label": "Window Size", "key": "window_size", "default": 8, "tip_key": "window_size"},
        {"label": "Hidden Rate", "key": "hidden_rate", "default": 4, "tip_key": "hidden_rate"},
        {"label": "Flash Attn", "key": "flash_attn", "default": "true", "tip_key": "flash_attn"},
        {"label": "Num Blocks", "key": "num_blocks", "default": "[6, 6, 6, 6, 6, 6]", "tip_key": "depths"},
        {"label": "Upsampler", "key": "upsampler", "default": "ps", "tip_key": "upsampler",
         "type": "combobox", "choices": ["ps", "pixelshuffle", "pixelshuffledirect", "dys", "nearest+conv"]},
    ],
    "hasn": [
        {"label": "Feat Channels", "key": "feature_channels", "default": 52, "tip_key": "feature_channels"},
    ],
    "hat": [
        {"label": "Upscale", "key": "upscale", "default": 4, "tip_key": "upscale"},
        {"label": "Window Size", "key": "window_size", "default": 16, "tip_key": "window_size"},
        {"label": "Embed Dim", "key": "embed_dim", "default": 180, "tip_key": "embed_dim"},
        {"label": "Compress", "key": "compress_ratio", "default": 3, "tip_key": "compress_ratio"},
        {"label": "Squeeze", "key": "squeeze_factor", "default": 30, "tip_key": "squeeze_factor"},
        {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]", "tip_key": "depths"},
        {"label": "Num Heads", "key": "num_heads", "default": "[6, 6, 6, 6, 6, 6]", "tip_key": "num_heads"},
        {"label": "QKV Bias", "key": "qkv_bias", "default": "true", "tip_key": "qkv_bias"},
    ],
    "hit_srf": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 60, "tip_key": "embed_dim"},
        {"label": "Base Win", "key": "base_win_size", "default": "[8, 8]", "tip_key": "base_win_size"},
        {"label": "Hier Win", "key": "hier_win_ratios", "default": "[0.5, 1, 2, 4, 6, 8]", "tip_key": "hier_win_ratios"},
        {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6]", "tip_key": "depths"},
        {"label": "Num Heads", "key": "num_heads", "default": "[6, 6, 6, 6]", "tip_key": "num_heads"},
    ],
    "hma": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 60, "tip_key": "embed_dim"},
        {"label": "Window Size", "key": "window_size", "default": 8, "tip_key": "window_size"},
        {"label": "Interval", "key": "interval_size", "default": 4, "tip_key": "interval_size"},
        {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6]", "tip_key": "depths"},
        {"label": "Num Heads", "key": "num_heads", "default": "[6, 6, 6, 6]", "tip_key": "num_heads"},
        {"label": "QKV Bias", "key": "qkv_bias", "default": "true", "tip_key": "qkv_bias"},
    ],
    "krgn": [
        {"label": "N Feats", "key": "n_feats", "default": 64, "tip_key": "num_feat"},
        {"label": "N ResGroups", "key": "n_resgroups", "default": 9, "tip_key": "n_resgroups"},
        {"label": "Dilation", "key": "dilation", "default": 3, "tip_key": "dilation"},
        {"label": "Act", "key": "act", "default": "lrelu", "tip_key": "act",
         "type": "combobox", "choices": ["lrelu", "relu", "gelu", "silu"]},
    ],
    "lmlt": [
        {"label": "Dim", "key": "dim", "default": 60, "tip_key": "embed_dim"},
        {"label": "N Blocks", "key": "n_blocks", "default": 8, "tip_key": "n_blocks"},
        {"label": "Window Size", "key": "window_size", "default": 8, "tip_key": "window_size"},
        {"label": "FFN Scale", "key": "ffn_scale", "default": 2.0, "tip_key": "ffn_scale"},
    ],
    "man": [
        {"label": "N ResBlocks", "key": "n_resblocks", "default": 36, "tip_key": "n_resblocks"},
        {"label": "N Feats", "key": "n_feats", "default": 180, "tip_key": "num_feat"},
        {"label": "Res Scale", "key": "res_scale", "default": 1.0, "tip_key": "res_scale"},
    ],
    "ninasr": [
        {"label": "N ResBlocks", "key": "n_resblocks", "default": 26, "tip_key": "n_resblocks"},
        {"label": "N Feats", "key": "n_feats", "default": 32, "tip_key": "num_feat"},
        {"label": "Expansion", "key": "expansion", "default": 2.0, "tip_key": "expansion_ratio"},
    ],
    "mosrv2": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "embed_dim"},
        {"label": "N Block", "key": "n_block", "default": 24, "tip_key": "n_blocks"},
        {"label": "Exp Ratio", "key": "expansion_ratio", "default": 1.5, "tip_key": "expansion_ratio"},
        {"label": "Unshuffle", "key": "unshuffle_mod", "default": "true", "tip_key": "unshuffle_mod"},
        {"label": "Upsampler", "key": "upsampler", "default": "pixelshuffledirect", "tip_key": "upsampler",
         "type": "combobox", "choices": ["pixelshuffledirect", "pixelshuffle", "dys", "nearest+conv"]},
    ],
    "moesr": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "embed_dim"},
        {"label": "N Blocks", "key": "n_blocks", "default": 9, "tip_key": "n_blocks"},
        {"label": "Exp Factor", "key": "expansion_factor", "default": 2.6, "tip_key": "expansion_ratio"},
        {"label": "Upsampler", "key": "upsampler", "default": "pixelshuffledirect", "tip_key": "upsampler",
         "type": "combobox", "choices": ["pixelshuffledirect", "pixelshuffle", "dys", "nearest+conv"]},
    ],
    "msdan": [
        {"label": "Channels", "key": "channels", "default": 48, "tip_key": "num_feat"},
        {"label": "Num DFEB", "key": "num_DFEB", "default": 8, "tip_key": "num_DFEB"},
    ],
    "plainusr": [
        {"label": "N Feat", "key": "n_feat", "default": 64, "tip_key": "num_feat"},
        {"label": "Attn Feat", "key": "attn_feat", "default": 16, "tip_key": "attn_feat"},
        {"label": "Im Feat", "key": "im_feat", "default": "[64, 48, 32]", "tip_key": "im_feat"},
    ],
    "plksr": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "embed_dim"},
        {"label": "N Blocks", "key": "n_blocks", "default": 28, "tip_key": "n_blocks"},
        {"label": "Kernel Size", "key": "kernel_size", "default": 17, "tip_key": "kernel_size"},
        {"label": "Split Ratio", "key": "split_ratio", "default": 0.25, "tip_key": "split_ratio"},
        {"label": "LK Type", "key": "lk_type", "default": "PLK", "tip_key": "lk_type",
         "type": "combobox", "choices": ["PLK", "SparsePLK", "RectSparsePLK"]},
        {"label": "Use EA", "key": "use_ea", "default": "true", "tip_key": "use_ea"},
    ],
    "realplksr": [
        {"label": "Upscale", "key": "upscale", "default": 4, "tip_key": "upscale"},
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "embed_dim"},
        {"label": "N Blocks", "key": "n_blocks", "default": 28, "tip_key": "n_blocks"},
        {"label": "Kernel Size", "key": "kernel_size", "default": 17, "tip_key": "kernel_size"},
        {"label": "Use EA", "key": "use_ea", "default": "true", "tip_key": "use_ea"},
        {"label": "Dysample", "key": "dysample", "default": "false", "tip_key": "use_dysample"},
    ],
    "rcan": [
        {"label": "N ResGroups", "key": "n_resgroups", "default": 10, "tip_key": "n_resgroups"},
        {"label": "N ResBlocks", "key": "n_resblocks", "default": 20, "tip_key": "n_resblocks"},
        {"label": "N Feats", "key": "n_feats", "default": 64, "tip_key": "num_feat"},
        {"label": "Reduction", "key": "reduction", "default": 16, "tip_key": "reduction"},
    ],
    "rgt": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 180, "tip_key": "embed_dim"},
        {"label": "Split Size", "key": "split_size", "default": "[8, 32]", "tip_key": "split_size"},
        {"label": "C Ratio", "key": "c_ratio", "default": 0.5, "tip_key": "c_ratio"},
        {"label": "Depth", "key": "depth", "default": "[6, 6, 6, 6, 6, 6, 6, 6]", "tip_key": "depths"},
        {"label": "Num Heads", "key": "num_heads", "default": "[6, 6, 6, 6, 6, 6, 6, 6]", "tip_key": "num_heads"},
        {"label": "QKV Bias", "key": "qkv_bias", "default": "true", "tip_key": "qkv_bias"},
    ],
    "eimn": [
        {"label": "Embed Dims", "key": "embed_dims", "default": 64, "tip_key": "embed_dims"},
        {"label": "Num Stages", "key": "num_stages", "default": 16, "tip_key": "num_stages"},
        {"label": "MLP Ratios", "key": "mlp_ratios", "default": 2.66, "tip_key": "mlp_ratios"},
        {"label": "Depths", "key": "depths", "default": 1, "tip_key": "depths"},
    ],
    "esrgan": [
        {"label": "Num Feat", "key": "num_feat", "default": 64, "tip_key": "num_feat"},
        {"label": "Num Block", "key": "num_block", "default": 23, "tip_key": "n_blocks"},
        {"label": "Num Grow Ch", "key": "num_grow_ch", "default": 32, "tip_key": "num_grow_ch"},
    ],
    "grformer": [
        {"label": "Window Size", "key": "window_size", "default": "[8, 32]", "tip_key": "window_size"},
        {"label": "Embed Dim", "key": "embed_dim", "default": 60, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6]", "tip_key": "depths"},
        {"label": "Num Heads", "key": "num_heads", "default": "[3, 3, 3, 3]", "tip_key": "num_heads"},
        {"label": "QKV Bias", "key": "qkv_bias", "default": "true", "tip_key": "qkv_bias"},
    ],
    "safmn": [
        {"label": "Dim", "key": "dim", "default": 36, "tip_key": "embed_dim"},
        {"label": "N Blocks", "key": "n_blocks", "default": 8, "tip_key": "n_blocks"},
        {"label": "FFN Scale", "key": "ffn_scale", "default": 2.0, "tip_key": "ffn_scale"},
    ],
    "span": [
        {"label": "Num In Ch", "key": "num_in_ch", "default": 3, "tip_key": "num_in_ch"},
        {"label": "Num Out Ch", "key": "num_out_ch", "default": 3, "tip_key": "num_out_ch"},
        {"label": "Feat Channels", "key": "feature_channels", "default": 48, "tip_key": "feature_channels"},
        {"label": "Norm", "key": "norm", "default": "true", "tip_key": "norm"},
    ],
    "spanplus": [
        {"label": "Num In Ch", "key": "num_in_ch", "default": 3, "tip_key": "num_in_ch"},
        {"label": "Num Out Ch", "key": "num_out_ch", "default": 3, "tip_key": "num_out_ch"},
        {"label": "Feat Channels", "key": "feature_channels", "default": 48, "tip_key": "feature_channels"},
        {"label": "Upsampler", "key": "upsampler", "default": "dys", "tip_key": "upsampler",
         "type": "combobox", "choices": ["dys", "ps", "lp", "conv"]},
    ],
    "srformer": [
        {"label": "Window Size", "key": "window_size", "default": 16, "tip_key": "window_size"},
        {"label": "Embed Dim", "key": "embed_dim", "default": 60, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6]", "tip_key": "depths"},
        {"label": "Num Heads", "key": "num_heads", "default": "[6, 6, 6, 6]", "tip_key": "num_heads"},
        {"label": "Patch Norm", "key": "patch_norm", "default": "true", "tip_key": "patch_norm"},
        {"label": "QKV Bias", "key": "qkv_bias", "default": "true", "tip_key": "qkv_bias"},
    ],
    "swinir": [
        {"label": "Img Size", "key": "img_size", "default": 64, "tip_key": "img_size"},
        {"label": "Window Size", "key": "window_size", "default": 8, "tip_key": "window_size"},
        {"label": "Embed Dim", "key": "embed_dim", "default": 60, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6]", "tip_key": "depths"},
        {"label": "Num Heads", "key": "num_heads", "default": "[6, 6, 6, 6]", "tip_key": "num_heads"},
        {"label": "Flash Attn", "key": "flash_attn", "default": "false", "tip_key": "flash_attn"},
        {"label": "QKV Bias", "key": "qkv_bias", "default": "true", "tip_key": "qkv_bias"},
    ],
    "swinir_medium": [
        {"label": "Img Size", "key": "img_size", "default": 64, "tip_key": "img_size"},
        {"label": "Window Size", "key": "window_size", "default": 8, "tip_key": "window_size"},
        {"label": "Embed Dim", "key": "embed_dim", "default": 60, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6]", "tip_key": "depths"},
    ],
    # ─── Entries for architectures from wiki — with real params where known ───
    "artcnn_r8f48": [
        {"label": "Filters", "key": "filters", "default": 48, "tip_key": "num_feat"},
        {"label": "N Blocks", "key": "n_block", "default": 8, "tip_key": "n_blocks"},
    ],
    "dat_2": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 180, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depth", "default": "[6,6,6,6,6,6]", "tip_key": "depths"},
        {"label": "Expansion", "key": "expansion_factor", "default": 2, "tip_key": "expansion_factor"},
    ],
    "ditn_real": [
        {"label": "Dim", "key": "dim", "default": 60, "tip_key": "embed_dim"},
        {"label": "ITL Blocks", "key": "ITL_blocks", "default": 4, "tip_key": "n_blocks"},
    ],
    "drct_xl": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 180, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[6]*14", "tip_key": "depths"},
    ],
    "eimn_l": [
        {"label": "Embed Dims", "key": "embed_dims", "default": 64, "tip_key": "embed_dims"},
        {"label": "Num Stages", "key": "num_stages", "default": 16, "tip_key": "num_stages"},
    ],
    "elan": [
        {"label": "C ELAN", "key": "c_elan", "default": 180, "tip_key": "embed_dim"},
        {"label": "M ELAN", "key": "m_elan", "default": 36, "tip_key": "n_blocks"},
    ],
    "elan_light": [
        {"label": "C ELAN", "key": "c_elan", "default": 60, "tip_key": "embed_dim"},
        {"label": "M ELAN", "key": "m_elan", "default": 24, "tip_key": "n_blocks"},
    ],
    "emt": [
        {"label": "Dim", "key": "dim", "default": 60, "tip_key": "embed_dim"},
        {"label": "N Blocks", "key": "n_blocks", "default": 6, "tip_key": "n_blocks"},
    ],
    "escrealm": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "embed_dim"},
        {"label": "N Blocks", "key": "n_blocks", "default": 10, "tip_key": "n_blocks"},
    ],
    "escrealm_xl": [
        {"label": "Dim", "key": "dim", "default": 128, "tip_key": "embed_dim"},
        {"label": "N Blocks", "key": "n_blocks", "default": 16, "tip_key": "n_blocks"},
    ],
    "esrgan_lite": [
        {"label": "Num Filters", "key": "num_filters", "default": 32, "tip_key": "num_feat"},
        {"label": "Num Blocks", "key": "num_blocks", "default": 12, "tip_key": "n_blocks"},
    ],
    "fdat": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 120, "tip_key": "embed_dim"},
        {"label": "Num Groups", "key": "num_groups", "default": 4, "tip_key": "n_blocks"},
    ],
    "fdat_light": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 108, "tip_key": "embed_dim"},
    ],
    "fdat_xl": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 180, "tip_key": "embed_dim"},
        {"label": "Num Groups", "key": "num_groups", "default": 6, "tip_key": "n_blocks"},
    ],
    "gaterv3": [
        {"label": "Dim", "key": "dim", "default": 32, "tip_key": "embed_dim"},
    ],
    "grl_s": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 128, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[4,4,4,4]", "tip_key": "depths"},
    ],
    "grl_t": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 64, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[4,4,4,4]", "tip_key": "depths"},
    ],
    "hat_m": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 180, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[6,6,6,6,6,6]", "tip_key": "depths"},
        {"label": "Window Size", "key": "window_size", "default": 16, "tip_key": "window_size"},
    ],
    "hat_s": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 144, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[6,6,6,6,6,6]", "tip_key": "depths"},
    ],
    "hit_sir": [],
    "hit_sng": [],
    "lkfmixer_b": [
        {"label": "Channels", "key": "channels", "default": 48, "tip_key": "num_feat"},
        {"label": "Num Blocks", "key": "num_block", "default": 8, "tip_key": "n_blocks"},
    ],
    "lkfmixer_l": [
        {"label": "Channels", "key": "channels", "default": 64, "tip_key": "num_feat"},
        {"label": "Num Blocks", "key": "num_block", "default": 12, "tip_key": "n_blocks"},
    ],
    "lkfmixer_t": [
        {"label": "Channels", "key": "channels", "default": 40, "tip_key": "num_feat"},
        {"label": "Num Blocks", "key": "num_block", "default": 6, "tip_key": "n_blocks"},
    ],
    "man_tiny": [
        {"label": "N Feats", "key": "n_feats", "default": 48, "tip_key": "num_feat"},
        {"label": "N ResBlocks", "key": "n_resblocks", "default": 5, "tip_key": "n_blocks"},
    ],
    "metaflexnet": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "embed_dim"},
    ],
    "metagan3": [
        {"label": "Dims", "key": "dims", "default": "[64,128,192,256]", "tip_key": "dims"},
    ],
    "moesr2": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "embed_dim"},
        {"label": "N Blocks", "key": "n_blocks", "default": 9, "tip_key": "n_blocks"},
    ],
    "mosr": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "embed_dim"},
        {"label": "N Blocks", "key": "n_block", "default": 24, "tip_key": "n_blocks"},
    ],
    "mosr_t": [
        {"label": "Dim", "key": "dim", "default": 48, "tip_key": "embed_dim"},
        {"label": "N Blocks", "key": "n_block", "default": 5, "tip_key": "n_blocks"},
    ],
    "rcan_l": [
        {"label": "N Feats", "key": "n_feats", "default": 96, "tip_key": "num_feat"},
    ],
    "rcan_unshuffle": [
        {"label": "Unshuffle Mod", "key": "unshuffle_mod", "default": "true", "tip_key": "unshuffle_mod"},
    ],
    "realcugan": [],
    "rgt_s": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 180, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depth", "default": "[6,6,6,6,6,6]", "tip_key": "depths"},
    ],
    "rtmosr": [
        {"label": "Dim", "key": "dim", "default": 32, "tip_key": "embed_dim"},
    ],
    "rtmosr_l": [
        {"label": "Unshuffle Mod", "key": "unshuffle_mod", "default": "true", "tip_key": "unshuffle_mod"},
    ],
    "rtmosr_ul": [],
    "scunet_aaf6aa": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "embed_dim"},
    ],
    "sebica": [],
    "sebica_mini": [],
    "seemore_t": [
        {"label": "Embedding Dim", "key": "embedding_dim", "default": 36, "tip_key": "embed_dim"},
        {"label": "Num Layers", "key": "num_layers", "default": 6, "tip_key": "n_blocks"},
    ],
    "srformerv2": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 240, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[4,4,4,4,4,4]", "tip_key": "depths"},
    ],
    "swin2sr_l": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 240, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[6]*9", "tip_key": "depths"},
    ],
    "swin2sr_m": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 180, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[6,6,6,6,6,6]", "tip_key": "depths"},
    ],
    "swin2sr_s": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 60, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[6,6,6,6]", "tip_key": "depths"},
    ],
    "swinir_m": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 180, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[6,6,6,6,6,6]", "tip_key": "depths"},
    ],
    "swinir_s": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 60, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[6,6,6,6]", "tip_key": "depths"},
    ],
    "temporalspan": [
        {"label": "Feature Ch", "key": "feature_channels", "default": 48, "tip_key": "feature_channels"},
        {"label": "Num Frames", "key": "num_frames", "default": 5, "tip_key": "num_frames"},
    ],
    "temporalspanv2": [
        {"label": "Feature Ch", "key": "feature_channels", "default": 48, "tip_key": "feature_channels"},
        {"label": "Num Frames", "key": "num_frames", "default": 5, "tip_key": "num_frames"},
        {"label": "Num Blocks", "key": "num_blocks", "default": 6, "tip_key": "n_blocks"},
    ],
    "tscunet": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "embed_dim"},
        {"label": "Clip Size", "key": "clip_size", "default": 5, "tip_key": "num_frames"},
    ],
    "tfdat": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 120, "tip_key": "embed_dim"},
        {"label": "Num Groups", "key": "num_groups", "default": 4, "tip_key": "n_blocks"},
    ],
    "ultracompact": [
        {"label": "Num Feat", "key": "num_feat", "default": 64, "tip_key": "num_feat"},
        {"label": "Num Conv", "key": "num_conv", "default": 8, "tip_key": "num_conv"},
    ],
    # ── AetherNet (Phhofm) — NeoSR arch, structural reparameterization + QAT support ─
    # Presets avec canaux/profondeurs fixes. Seul mlp_ratio est sûrement overridable via **kwargs.
    "aether_mobile": [
        {"label": "MLP Ratio", "key": "mlp_ratio", "default": 1.5, "tip_key": "aether_mlp_ratio"},
    ],
    "aether_tiny": [
        {"label": "MLP Ratio", "key": "mlp_ratio", "default": 1.5, "tip_key": "aether_mlp_ratio"},
    ],
    "aether_small": [
        {"label": "MLP Ratio", "key": "mlp_ratio", "default": 1.5, "tip_key": "aether_mlp_ratio"},
    ],
    "aether_medium": [
        {"label": "MLP Ratio", "key": "mlp_ratio", "default": 1.5, "tip_key": "aether_mlp_ratio"},
    ],
    "aether_large": [
        {"label": "MLP Ratio", "key": "mlp_ratio", "default": 1.5, "tip_key": "aether_mlp_ratio"},
    ],
    "aether_pro": [
        {"label": "MLP Ratio", "key": "mlp_ratio", "default": 1.75, "tip_key": "aether_mlp_ratio"},
    ],
    "aether_extreme": [
        {"label": "MLP Ratio", "key": "mlp_ratio", "default": 2.0, "tip_key": "aether_mlp_ratio"},
    ],
}

DISC_FIELDS = {
    # NeoSR discriminators
    "unet": [
        {"label": "Num Feat", "key": "num_feat", "default": 64, "tip_key": "num_feat"},
        {"label": "Skip Connection", "key": "skip_connection", "default": "true", "tip_key": "skip_connection"},
    ],
    # DUnet takes its width only (traiNNer-redux: num_feat, NeoSR: dim — renamed by the
    # generator); the "N Blocks" field crashed both engines (unexpected keyword 'n_blocks')
    "dunet": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "embed_dim"},
    ],
    "metagan": [
        {"label": "Dims", "key": "dims", "default": "[48, 96, 192, 288]", "tip_key": "dims"},
        {"label": "Blocks", "key": "blocks", "default": "[3, 3, 9, 3]", "tip_key": "blocks"},
        {"label": "Attention", "key": "attention", "default": "true", "tip_key": "attention"},
        {"label": "Head Dim", "key": "head_dim", "default": 32, "tip_key": "head_dim"},
    ],
    "ea2fpn": [
        {"label": "Seg Channels", "key": "segmentation_channels", "default": 64, "tip_key": "segmentation_channels"},
        {"label": "Pyramid Channels", "key": "pyramid_channels", "default": 64, "tip_key": "pyramid_channels"},
        {"label": "Class Num", "key": "class_num", "default": 6, "tip_key": "class_num"},
    ],
    "patchgan": [
        {"label": "Num Feat", "key": "num_feat", "default": 64, "tip_key": "num_feat"},
        {"label": "Num Layers", "key": "num_layers", "default": 3, "tip_key": "num_layers"},
        {"label": "Use SN", "key": "use_sn", "default": "true", "tip_key": "use_sn"},
        {"label": "Use Sigmoid", "key": "use_sigmoid", "default": "false", "tip_key": "use_sigmoid"},
    ],
    # Redux discriminators
    "unetdiscriminatorsn": [
        {"label": "Num Feat", "key": "num_feat", "default": 64, "tip_key": "num_feat"},
        {"label": "Skip Connection", "key": "skip_connection", "default": "true", "tip_key": "skip_connection"},
    ],
    "metagan2": [
        {"label": "Dims", "key": "dims", "default": "[32, 64, 128, 192]", "tip_key": "dims"},
        {"label": "Blocks", "key": "blocks", "default": "[3, 3, 15, 3]", "tip_key": "blocks"},
        {"label": "Downs", "key": "downs", "default": "[4, 2, 2, 2]", "tip_key": "downs"},
    ],
    "patchgandiscriminatorsn": [
        {"label": "NDF", "key": "ndf", "default": 64, "tip_key": "num_feat"},
        {"label": "N Layers", "key": "n_layers", "default": 3, "tip_key": "num_layers"},
        {"label": "Use Sigmoid", "key": "use_sigmoid", "default": "false", "tip_key": "use_sigmoid"},
    ],
    "multiscalepatchgandiscriminatorsn": [
        {"label": "NDF", "key": "ndf", "default": 64, "tip_key": "num_feat"},
        {"label": "N Layers", "key": "n_layers", "default": 3, "tip_key": "num_layers"},
        {"label": "Num D", "key": "num_d", "default": 3, "tip_key": "num_d"},
    ],
    "vggstylediscriminator": [
        {"label": "Num Feat", "key": "num_feat", "default": 64, "tip_key": "num_feat"},
        {"label": "Input Size", "key": "input_size", "default": 128, "tip_key": "input_size"},
    ],
    # docres_discriminator (docres_arch.py, @TESTARCH_REGISTRY) — simple Conv+LeakyReLU
    # stack. heads/ffn_expansion_factor/LayerNorm_type existent dans la signature mais
    # ne sont JAMAIS utilisés dans le forward (dead params) → non exposés ici, seuls
    # dim/num_blocks/bias affectent réellement l'architecture. build_network() résout
    # TESTARCH_REGISTRY en fallback (traiNNer/archs/__init__.py) → utilisable tel quel
    # comme network_d.
    "docres_discriminator": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "embed_dim"},
        {"label": "Num Blocks", "key": "num_blocks", "default": "[1, 2, 2, 3]", "tip_key": "n_blocks"},
        {"label": "Bias", "key": "bias", "default": "false", "tip_key": "bias"},
    ],
    # spectral_disc (spectral_disc_arch.py, @ARCH_REGISTRY, Redux only) — VGG-style
    # discriminator run on the Fourier spectrum of the input (spectrum_transform())
    # instead of the raw image. Ported from DualFormer (ICCV 2023 paper). See
    # "net_d_type" / DISC_DISPLAY_NAMES tooltip for the paper reference and the
    # "meant to run alongside a spatial discriminator" caveat.
    "spectraldiscriminator": [
        {"label": "Num Feat", "key": "num_feat", "default": 64, "tip_key": "num_feat"},
        {"label": "Patch Size", "key": "patch_size", "default": 32, "tip_key": "spectral_disc_patch_size"},
        {"label": "Spec Type", "key": "spec_type", "default": "power", "type": "combobox",
         "choices": ["power", "magnitude", "full"], "tip_key": "spectral_disc_spec_type"},
        {"label": "Reduction", "key": "reduction", "default": "none", "type": "combobox",
         "choices": ["none", "gray", "mean"], "tip_key": "spectral_disc_reduction"},
        {"label": "Window", "key": "window", "default": "none", "type": "combobox",
         "choices": ["none", "hann"], "tip_key": "spectral_disc_window"},
        {"label": "Scale", "key": "scale", "default": "linear", "type": "combobox",
         "choices": ["linear", "log"], "tip_key": "spectral_disc_scale"},
        {"label": "Fix Normalize", "key": "fix_normalize", "default": "false", "tip_key": "spectral_disc_fix_normalize"},
        {"label": "Pool", "key": "pool", "default": "avg", "type": "combobox",
         "choices": ["avg", "max"], "tip_key": "spectral_disc_pool"},
        {"label": "Use Spectral Norm", "key": "use_spectral_norm", "default": "false", "tip_key": "use_sn"},
    ],
    # nextsrgan_disc (nextsrgan_disc_arch.py, @ARCH_REGISTRY, Redux only) — "ConvNeXt-based"
    # discriminator ported from the official NeXtSRGAN TF repo (DiscriminatorVGG128 in
    # modules/nextsrgan.py). See "net_d_type" / DISC_DISPLAY_NAMES tooltip for the paper
    # reference and the "actually a VGG128-style stack, not real ConvNeXt" honesty note.
    "nextsrgandiscriminator": [
        {"label": "Num Feat", "key": "num_feat", "default": 64, "tip_key": "num_feat"},
        {"label": "Use Spectral Norm", "key": "use_spectral_norm", "default": "false", "tip_key": "use_sn"},
    ],
    # projected_disc (projected_disc_arch.py, @ARCH_REGISTRY, Redux only) — Projected GAN's
    # discriminator: FROZEN pretrained timm tf_efficientnet_lite0 backbone (multi-scale
    # feature extractor) + small trainable classification head (+ optional CCM/CSM
    # projection convs). Ported from autonomousvision/projected-gan (NeurIPS 2021 paper).
    # See "net_d_type" / DISC_DISPLAY_NAMES tooltip for the paper reference and the
    # "general GAN technique, not SR-specific" honesty note. First forward pass downloads
    # the backbone weights (~15-20 MB) via timm — requires internet once.
    "projecteddiscriminator": [
        {"label": "Proj Channels (cout)", "key": "cout", "default": 64, "tip_key": "projected_disc_cout"},
        {"label": "Expand Channels", "key": "expand", "default": "true", "tip_key": "projected_disc_expand"},
        {"label": "Proj Type", "key": "proj_type", "default": "csm", "type": "combobox",
         "choices": ["none", "ccm", "csm"], "tip_key": "projected_disc_proj_type"},
        {"label": "Num Discs", "key": "num_discs", "default": 4, "type": "combobox",
         "choices": [1, 2, 3, 4], "tip_key": "projected_disc_num_discs"},
        {"label": "Separable Convs", "key": "separable", "default": "false", "tip_key": "projected_disc_separable"},
        {"label": "PatchGAN Head", "key": "patch", "default": "false", "tip_key": "projected_disc_patch"},
        {"label": "Diff Augment", "key": "use_diffaug", "default": "true", "tip_key": "projected_disc_use_diffaug"},
        {"label": "Interp to 224", "key": "interp224", "default": "true", "tip_key": "projected_disc_interp224"},
        {"label": "Pretrained Backbone", "key": "pretrained_backbone", "default": "true", "tip_key": "projected_disc_pretrained_backbone"},
    ],
}

# Per-engine discriminator names
NEOSR_DISC_LIST = ["unet", "dunet", "patchgan", "metagan", "ea2fpn"]
REDUX_DISC_LIST = ["dunet", "unetdiscriminatorsn", "metagan2", "patchgandiscriminatorsn", "multiscalepatchgandiscriminatorsn", "vggstylediscriminator", "docres_discriminator", "spectraldiscriminator", "nextsrgandiscriminator", "projecteddiscriminator"]

# Friendly display names for long discriminator type names
DISC_DISPLAY_NAMES = {
    "unetdiscriminatorsn": "UNet-SN",
    "patchgandiscriminatorsn": "PatchGAN-SN",
    "multiscalepatchgandiscriminatorsn": "MultiPatchGAN-SN",
    "vggstylediscriminator": "VGG-Style",
    "dunet": "DUNet",
    "unet": "UNet",
    "patchgan": "PatchGAN",
    "metagan": "MetaGAN",
    "metagan2": "MetaGAN2",
    "ea2fpn": "EA2-FPN",
    "docres_discriminator": "DocRes-Disc",
    "spectraldiscriminator": "Spectral (DualFormer)",
    "nextsrgandiscriminator": "NeXtSRGAN",
    "projecteddiscriminator": "Projected GAN",
}

# Reverse mapping: display name → internal name
DISC_INTERNAL_NAMES = {v: k for k, v in DISC_DISPLAY_NAMES.items()}

# Per-engine GAN loss types
NEOSR_GAN_TYPES = ["bce", "mse", "huber"]
REDUX_GAN_TYPES = ["vanilla", "wgan", "hinge", "lsgan"]

OPTIMIZERS = [
    "AdamW", "Adam", "NAdam", "Adan",
    "AdamW_Win", "AdamW_SF", "Adan_SF", "SOAP_SF"
]

# Per-engine optimizer lists
NEOSR_OPTIMIZERS = [
    "Adam", "AdamW", "NAdam", "Adan",
    "AdamW_Win", "AdamW_SF", "Adan_SF", "SOAP_SF",
]

# traiNNer-redux (dev) n'enregistre que ces optimiseurs dans son OPTIMIZER_REGISTRY.
# SGD/RAdam/Adadelta/Adagrad → "No object named '<x>' found in 'optimizer' registry"
# (confirmé harnais #6) → retirés pour ne pas proposer un choix qui plante au train.
REDUX_OPTIMIZERS = [
    "Adam", "AdamW", "NAdam",
]

SCHEDULERS = [
    "MultiStepLR", "CosineAnnealing", "CosineAnnealingRestart",
    "CyclicLR", "OneCycleLR"
]

# Per-engine scheduler lists
# NeoSR's setup_schedulers only builds these two (anything else: "Scheduler X is not
# implemented yet", exit at launch — CosineAnnealingRestart / CyclicLR / OneCycleLR were
# offered and could never start).
NEOSR_SCHEDULERS = [
    "MultiStepLR", "CosineAnnealing",
]

REDUX_SCHEDULERS = [
    "MultiStepLR", "CosineAnnealingLR", "StepLR",
    "ExponentialLR", "ReduceLROnPlateau",
]

# Per-engine scale options
NEOSR_SCALES = ["1", "2", "3", "4", "6", "8"]
REDUX_SCALES = ["1", "2", "3", "4", "8"]

# Per-engine architecture families
NEOSR_ARCH_FAMILIES = {
    "✨ Recommandé": ["omnisr", "span", "realplksr", "esrgan", "compact"],
    # neosr n'a PAS ultracompact (seulement compact) → retiré (sinon KeyError arch registry)
    "🚀 Léger / Rapide": ["span", "spanplus", "compact", "safmn", "lmlt", "plksr", "realplksr", "cugan", "ninasr"],
    # neosr expose hat_s/hat_m/hat_l (pas de "hat" nu) ; artcnn = redux-only (absent neosr)
    "🤖 Transformers (Lourd)": ["hat_s", "hat_m", "hat_l", "swinir_small", "swinir_medium", "dat_s", "srformer_medium", "drct", "atd"],
    "🎨 GAN / Restauration": ["esrgan", "rcan"],
    "📦 Autres": ["cfsr", "craft", "dct", "dctlsa", "ditn", "esc", "eimn", "flexnet", "grformer", "hasn", "hit_srf", "hma", "krgn", "man", "moesr", "mosrv2", "msdan", "plainusr", "rgt", "asid"],
    "🆕 Nouveaux / Communauté": [
        # v2.5.5: CATANet (NeoSR) — Token Aggregation Block + LRSA
        "catanet",
        # v2.5.6: AetherNet (Phhofm) — structural reparameterization, QAT, deployment-first
        "aether_mobile", "aether_tiny", "aether_small",
        "aether_medium", "aether_large", "aether_pro", "aether_extreme",
    ],
}

def _pending_arch_available(filename: str) -> bool:
    """Archs held back from public builds until their author agrees (WireSR, FDAT-RD):
    list them only when their file exists (developer's custom_archs_pending/, the
    shipped custom_archs/, or already in the engine)."""
    import os
    _here = os.path.dirname(os.path.abspath(__file__))
    if os.path.isfile(os.path.join(_here, "custom_archs_pending", filename)) or \
            os.path.isfile(os.path.join(_here, "custom_archs", filename)):
        return True
    try:
        from src.core.engine_paths import redux_path
        return os.path.isfile(os.path.join(redux_path(), "traiNNer", "archs", filename))
    except Exception:
        return False


def _wiresr_available() -> bool:
    return _pending_arch_available("wiresr_arch.py")


# v2.5.6: ParagonSR (Phhofm)
_PARAGONSR_ARCHS = [
    "paragonsr_nano", "paragonsr_tiny", "paragonsr_xs",
    "paragonsr_s", "paragonsr_m", "paragonsr_l", "paragonsr_xl", "paragonsr_anime",
    "paragonsr2_realtime", "paragonsr2_stream", "paragonsr2_photo",
    "paragonsr2_pro", "paragonsr2_ultimate", "paragonsr2_ultimate_v2",
]


_FDAT_RD3_PRESETS = (
    ("fdat_rd3_small", 4, 64),
    ("fdat_rd3_medium", 4, 128),
    ("fdat_rd3_large", 6, 256),
)


REDUX_ARCH_FAMILIES = {
    # Catégorisation basée sur bench Redux 2026-05-19 (GTX 1080 Ti, scale=1)
    # 2.6.1: benchmark 2x 5000 it L1 (PULSE 40.14 > WSR compact 39.72 > SPAN 37.80 > SPANF3
    # 37.38 dB), FDAT-RD3 small for quality / TensorRT, OmniSR = the default arch.
    "✨ Recommandé": ["pulse", "wsr_compact", "spanf3", "span_s", "realplksr", "omnisr", "fdat_rd3_small", "artcnn_r16f96"],
    "🚀 Léger / Rapide": [
        "compact", "ultracompact", "superultracompact",
        "span", "span_s", "spanv2", "spanv2_f48", "spanf", "spanf3", "spanplus", "spanplus_s", "spanplus_st", "spanplus_sts",
        "rtmosr", "rtmosr_l", "rtmosr_ul", "mosr_t", "mosrv2",
        "artcnn_r16f96", "artcnn_r8f64", "artcnn_r8f48", "artcnn_r3f24",
        "esrgan_lite", "safmn", "sebica", "sebica_mini", "lmlt_tiny", "man_tiny",
        "plksr_tiny", "realplksr_tiny", "lkfmixer_t", "seemore_t", "gaterv3_s",
        "plksr", "realplksr", "esrgan", "realcugan",
    ],
    "🤖 Transformers / Attention": [
        "swinir_s", "swinir_m", "swinir_l", "swin2sr_s", "swin2sr_m", "swin2sr_l",
        "hat_s", "hat_m", "hat_l",
        "hat_iln_l", "hat_iln_l_aligned", "hat_iln_m", "hat_iln_m_aligned", "hat_iln_s",
        "dat", "dat_2", "dat_light", "dat_s",
        "dat_iln", "dat_iln_s", "dat_iln_2", "dat_iln_light",
        "srformer", "srformerv2",
        "drct", "drct_l", "drct_xl",  # drct_s n'est PAS enregistré côté moteur (KeyError) → retiré
        "atd", "atd_light",
        "elan", "elan_light",
        "omnisr", "ucan", "ucan_l",
    ],
    "🎨 GAN / Restauration": ["esrgan", "esrgan_lite", "rcan", "rcan_l", "rcan_unshuffle", "artcnn_r16f96", "artcnn_r8f64", "artcnn_r8f48", "artcnn_r3f24", "scunet_aaf6aa"],
    "🎞️ Vidéo / Temporal": ["temporalspan", "temporalspanv2", "tscunet", "tfdat", "tfdatv2", "motsr"],
    "🗎 Restauration Document": ["docres_base", "docres_large"],
    "🧪 Expérimental / Lourd": [
        "man", "man_light", "safmn_l",
        "eimn_a", "eimn_l", "lmlt_base", "lmlt_large",
        "ditn_real", "gaterv3", "lkfmixer_b", "lkfmixer_l", "mosr",
        "moesr2", "rgt", "rgt_s", "fdat", "fdat_light", "fdat_xl",
        "grl_b", "grl_s", "grl_t", "hit_sir", "hit_sng",
        "cascadedgaze", "craft", "dctlsa", "dwt", "dwt_s",
        "emt", "escrealm", "escrealm_xl", "metaflexnet",
        "flexnet", "srformer_light",
    ],
    "🆕 Nouveaux / Communauté": [
        # v2.5.5 end-to-end tested: CATANet(NeoSR only), SMoSR, SpanF, SpanC(=spanpp), SpanPP, GFISRv2
        "smosr",
        "spanf",      # SPAN simplifié, très léger
        "spanpp",     # SpanC / SpanPP — IGConv multi-scale (SpanC = nom registre, spanpp = nom UI)
        "gfisrv2",
        "figsr",
        *_PARAGONSR_ARCHS,
        # branche expérimentale : ports Mamba (csguoh/MambaIR), scan pur-PyTorch (pas de compil CUDA, plus lent que le kernel officiel)
        "mambair", "mambairv2", "dwmamba",
        # v2.6 : traiNNer-redux master (Phhofm) — HEART = transformer type HAT-iLN (lourd),
        # NERVE = ResNet conv sans normalisation (très léger)
        "heart", "nerve",
        # PULSE (Phhofm, HF Phips/PULSE) — petit frère de NERVE : base fixe Magic Kernel
        # Sharp 2013 + 8 blocs conv-ReLU-conv, graphe Conv/ReLU/DepthToSpace (TRT/NCNN)
        "pulse", "pulse_fast",
        # LSM (Choi et al., CVPR 2026 Findings) — attention locale et LRU modulée.
        "lsm_light", "lsm_s", "lsm",
        # WireSR (CF2lter) — anti-aliasing / lignes fines (modèle 1x_Wired)
        *(["wiresr"] if _wiresr_available() else []),
        # FDAT-RD (stinkybread) — FDAT + fenêtres rectangulaires 10×30 + dictionnaire de
        # tokens, anime DVD/LD → BluRay, export TensorRT statique
        *(["fdat_rd_small", "fdat_rd_medium", "fdat_rd_large"]
          if _pending_arch_available("fdat_rd_arch.py") else []),
        *[name for name, _, _ in _FDAT_RD3_PRESETS],
        # WSR (Rift73) — tronc résiduel large + flux de contexte LR/4 (+ attention Halo
        # pour wsr / wsr_compact) ; convolutif, export TensorRT simple
        "wsr_mobile", "wsr_superultracompact", "wsr_ultracompact", "wsr_compact", "wsr",
        # DUAL (Rift73) — transformer double contexte (fenêtres 16 + voisinage 32/64),
        # lourd : chemins rapides BF16/Triton absents sur Pascal (1080 Ti)
        "dual_light", "dual_xs", "dual_s", "dual_m", "dual_l", "dual_xl",
    ],
    "🏆 ParagonSR (Phhofm)": _PARAGONSR_ARCHS,
}

# English-label versions of the family dicts (same arch lists, translated keys)
NEOSR_ARCH_FAMILIES_EN = {
    "✨ Recommended": ["omnisr", "span", "realplksr", "esrgan", "compact"],
    "🚀 Light / Fast": ["span", "spanplus", "compact", "safmn", "lmlt", "plksr", "realplksr", "cugan", "ninasr"],
    "🤖 Transformers (Heavy)": ["hat_s", "hat_m", "hat_l", "swinir_small", "swinir_medium", "dat_s", "srformer_medium", "drct", "atd"],
    "🎨 GAN / Restoration": ["esrgan", "rcan"],
    "📦 Other": ["cfsr", "craft", "dct", "dctlsa", "ditn", "esc", "eimn", "flexnet", "grformer", "hasn", "hit_srf", "hma", "krgn", "man", "moesr", "mosrv2", "msdan", "plainusr", "rgt", "asid"],
    "🆕 New / Community": ["catanet", "aether_mobile", "aether_tiny", "aether_small",
                          "aether_medium", "aether_large", "aether_pro", "aether_extreme"],
}

REDUX_ARCH_FAMILIES_EN = {
    # 2.6.1: benchmark 2x 5000 it L1 (PULSE 40.14 > WSR compact 39.72 > SPAN 37.80 > SPANF3
    # 37.38 dB), FDAT-RD3 small for quality / TensorRT, OmniSR = the default arch.
    "✨ Recommended": ["pulse", "wsr_compact", "spanf3", "span_s", "realplksr", "omnisr", "fdat_rd3_small", "artcnn_r16f96"],
    "🚀 Light / Fast": REDUX_ARCH_FAMILIES["🚀 Léger / Rapide"],
    "🤖 Transformers / Attention": REDUX_ARCH_FAMILIES["🤖 Transformers / Attention"],
    "🎨 GAN / Restoration": ["esrgan", "esrgan_lite", "rcan", "rcan_l", "rcan_unshuffle", "artcnn_r16f96", "artcnn_r8f64", "artcnn_r8f48", "artcnn_r3f24", "scunet_aaf6aa"],
    "🎞️ Video / Temporal": ["temporalspan", "temporalspanv2", "tscunet", "tfdat", "tfdatv2", "motsr"],
    "🗎 Document Restoration": REDUX_ARCH_FAMILIES["🗎 Restauration Document"],
    "🧪 Experimental / Heavy": REDUX_ARCH_FAMILIES["🧪 Expérimental / Lourd"],
    "🆕 New / Community": REDUX_ARCH_FAMILIES["🆕 Nouveaux / Communauté"],  # includes spanf + spanpp(=SpanC)
    "🏆 ParagonSR (Phhofm)": REDUX_ARCH_FAMILIES["🏆 ParagonSR (Phhofm)"],
}


def get_arch_families(engine: str = "neosr") -> dict:
    """Return architecture families dict in the active language."""
    # Qt UI language (qt_ui.i18n) takes priority — it's the one actually driven by the
    # language switch in the Qt app. Falls back to the old CTk translator for the
    # legacy src/ui app, which never touches qt_ui.i18n.
    try:
        from qt_ui.i18n import get_lang
        if get_lang() == "en":
            return REDUX_ARCH_FAMILIES_EN if "redux" in engine.lower() else NEOSR_ARCH_FAMILIES_EN
    except Exception:
        pass
    try:
        from src.core.translations import get_translator
        tr = get_translator()
        if tr and getattr(tr, 'language', 'fr') == 'en':
            return REDUX_ARCH_FAMILIES_EN if "redux" in engine.lower() else NEOSR_ARCH_FAMILIES_EN
    except Exception:
        pass
    return REDUX_ARCH_FAMILIES if "redux" in engine.lower() else NEOSR_ARCH_FAMILIES


VRAM_FACTORS = {
    "omnisr": 1.2, "dat": 1.6, "hat": 1.5, "span": 0.8,
    "realplksr": 1.1, "esrgan": 1.0, "swinir": 1.4, "swinir_medium": 1.4,
    "rcan": 1.2, "compact": 0.5, "asid": 1.3,
    "drct": 1.5, "hit_srf": 1.3, "mosrv2": 1.2, "safmn": 0.8,
    "atd": 1.5, "cfsr": 1.0, "craft": 1.2, "cugan": 0.9, "dct": 1.3,
    "dctlsa": 1.2, "ditn": 1.0, "esc": 1.1, "flexnet": 1.2, "hma": 1.3,
    "krgn": 1.0, "lmlt": 1.0, "man": 1.4, "moesr": 1.2, "msdan": 1.0,
    "plainusr": 1.0, "plksr": 1.1, "rgt": 1.6, "eimn": 1.0, "grformer": 1.3,
    "spanplus": 0.9, "srformer": 1.3,
    "omnisr": 1.2, "dat": 1.6, "hat": 1.5, "span": 0.8,
    # neosr-specific aliases (correct registry names)
    "dat_s": 1.6, "dat_2": 1.8, "srformer_medium": 1.3, "swinir_small": 1.2,
    "catanet": 1.4,
    # NinaSR (ninasr_arch.py) — simple residual conv net (ResBlock + SE-attention),
    # léger comme compact/span
    "ninasr": 0.6,
}

DISC_VRAM_FACTORS = {
    "unet": 0.4, "dunet": 0.6, "patchgan": 0.2,
    "metagan": 0.8, "ea2fpn": 0.7,
    # spectral_disc (Redux only) : VGG-style conv stack, comparable à vggstylediscriminator,
    # + buffer FFT complexe temporaire non fusionné dans spectrum_transform() → majoration
    # prudente. Non calibré (pas de mesure torch.cuda.memory_reserved() réelle).
    "spectraldiscriminator": 0.5,
    # nextsrgan_disc (Redux only) : quasi identique en taille/coût à vggstylediscriminator
    # (même topologie conv 5 étages, seule différence GELU vs LeakyReLU + tête GAP+Linear(1)
    # au lieu de Flatten+2FC, donc légèrement MOINS de paramètres FC). Valeur alignée sur
    # vggstylediscriminator par prudence. Non calibré (pas de mesure torch.cuda.memory_reserved()
    # réelle) — à ajuster si un profiling réel est fait.
    "nextsrgandiscriminator": 0.5,
    # projected_disc (Redux only) : PAS calibré (pas de mesure torch.cuda.memory_reserved()
    # réelle) — estimation prudente PAR EXCÈS. Même si le backbone timm tf_efficientnet_lite0
    # est gelé (requires_grad=False), ses activations intermédiaires doivent quand même être
    # conservées pour le backward (le gradient doit remonter jusqu'à l'image d'entrée pour la
    # loss du générateur), donc son coût mémoire forward+backward n'est PAS gratuit malgré le
    # gel des poids. S'ajoute la tête multi-échelle (jusqu'à 4 mini-discriminateurs en //) +
    # les convs CCM/CSM (cross-scale mixing = upsampling en pyramide, plusieurs cartes de
    # features simultanées). Valeur nettement plus haute que spectral_disc/nextsrgan_disc
    # (qui n'ont aucun backbone séparé) car ce discriminateur combine un backbone ImageNet
    # + une tête multi-échelle. À ajuster fortement si un profiling réel est fait.
    "projecteddiscriminator": 0.9,
}

ARCH_PROFILES = {
    "omnisr":      [7, 6, 8, 6, 6, 8, 8],
    "dat":         [8, 7, 9, 4, 3, 7, 9],
    "hat":         [8, 8, 9, 3, 4, 7, 9],
    "span":        [6, 5, 7, 9, 8, 9, 5],
    "realplksr":   [7, 6, 8, 8, 7, 8, 7],
    "plksr":       [7, 6, 8, 8, 7, 8, 6],
    "esrgan":      [6, 5, 6, 7, 7, 7, 7],
    "swinir":      [7, 7, 8, 4, 5, 7, 8],
    "swinir_medium": [7, 7, 8, 4, 5, 7, 8],
    "rcan":        [6, 5, 9, 5, 6, 8, 6],
    "compact":     [5, 4, 6, 10, 10, 9, 4],
    "asid":        [7, 6, 8, 5, 5, 8, 7],
    "drct":        [9, 8, 8, 2, 2, 6, 9],
    "hit_srf":     [7, 7, 8, 5, 5, 7, 7],
    "mosrv2":      [6, 6, 7, 8, 7, 8, 6],
    "safmn":       [6, 5, 7, 9, 9, 8, 6],
    "spanplus":    [6, 5, 7, 8, 8, 9, 5],
    "srformer":         [8, 7, 8, 4, 4, 7, 8],
    "srformer_medium":  [8, 7, 8, 4, 4, 7, 8],
    "dat_s":            [8, 7, 9, 4, 3, 7, 9],
    "dat_2":            [8, 7, 9, 3, 3, 7, 9],
    "swinir_small":     [7, 7, 8, 5, 5, 7, 7],
    "cugan":       [7, 6, 7, 9, 8, 10, 3],
    "atd":         [8, 7, 8, 4, 4, 7, 8],
    "cfsr":        [7, 6, 7, 7, 7, 7, 7],
    "craft":       [7, 7, 8, 5, 5, 7, 7],
    "dct":         [7, 7, 8, 5, 5, 7, 7],
    "dctlsa":      [7, 6, 8, 6, 6, 7, 7],
    "ditn":        [6, 5, 7, 9, 9, 8, 6],
    "esc":         [7, 6, 8, 7, 7, 8, 6],
    "flexnet":     [7, 6, 8, 6, 6, 7, 7],
    "hasn":        [7, 6, 7, 6, 6, 7, 7],
    "hma":         [7, 7, 8, 5, 5, 7, 8],
    "krgn":        [6, 5, 7, 8, 8, 8, 6],
    "lmlt":        [6, 5, 7, 9, 9, 8, 6],
    "man":         [7, 6, 8, 5, 5, 7, 8],
    "moesr":       [7, 6, 7, 6, 6, 8, 6],
    "msdan":       [6, 5, 7, 8, 8, 8, 6],
    "plainusr":    [6, 5, 7, 8, 8, 7, 6],
    "rgt":         [9, 8, 9, 2, 2, 6, 9],
    "eimn":        [7, 6, 7, 8, 8, 7, 7],
    "grformer":    [8, 7, 8, 4, 4, 7, 8],
    "ninasr":      [6, 5, 7, 9, 9, 7, 6],   # léger, résiduel conv + SE-attention locale
    "default":     [5, 5, 5, 5, 5, 5, 5],
    "artcnn_r16f96": [7, 6, 7, 7, 7, 7, 6],
    "artcnn_r3f24":  [5, 4, 5, 9, 9, 6, 4],
    "atd_light":     [7, 6, 7, 6, 6, 7, 7],
    "dat_light":     [7, 6, 8, 6, 5, 7, 8],
    "dat_s":         [8, 7, 9, 4, 4, 7, 9],
    "dis_balanced":  [6, 6, 6, 8, 8, 6, 6],
    "drct_l":        [9, 8, 8, 1, 1, 6, 9],
    "dwt_s":         [8, 7, 8, 4, 4, 7, 8],
    "eimn_a":        [7, 6, 7, 8, 8, 7, 7],
    "elan_light":    [6, 6, 7, 9, 9, 8, 6],
    "fdat_light":    [7, 6, 8, 6, 6, 7, 7],
    "fdat_xl":       [9, 8, 9, 2, 2, 7, 9],
    "grl_b":         [9, 8, 9, 2, 2, 7, 9],
    "hat_l":         [9, 8, 9, 2, 2, 7, 9],
    "man_light":     [7, 6, 8, 6, 6, 7, 7],
    "mosr_t":        [6, 5, 6, 9, 9, 7, 6],
    "plksr_tiny":    [6, 5, 7, 9, 9, 7, 6],
    "realplksr_large": [8, 7, 8, 7, 6, 8, 8],
    "rtmosr":        [6, 5, 6, 9, 9, 7, 6],
    "safmn_l":       [7, 6, 8, 7, 7, 7, 7],
    "sebica":        [7, 6, 7, 7, 7, 7, 6],
    "span_s":        [6, 5, 7, 9, 9, 8, 5],
    "smosr":         [6, 5, 7, 9, 9, 8, 5],   # compétitif SPAN-S, VRAM ~407M — léger
    "spanf":         [6, 5, 7, 10, 10, 8, 5],  # SPAN simplifié, SPAB1 blocks, très léger
    "spanpp":         [6, 6, 8, 8, 8, 8, 5],    # SpanC multi-scale IGConv, SPAB reparamétrisable
    "catanet":       [7, 7, 8, 4, 4, 7, 8],    # CATANet transformer TAB+LRSA, NeoSR
    "gfisrv2":       [6, 7, 8, 7, 7, 7, 6],    # GFISRv2 GatedCNN + FFT-inspired, multi-upsampler, PSNR fiable
    "figsr":         [7, 8, 7, 6, 7, 8, 6],    # FIGSR Fourier-Inception-Gated, meilleure texture/détail, légèrement plus lent
    "mambair":       [9, 8, 9, 2, 2, 6, 9],    # MambaIR (ECCV2024) — SSM linéaire, lourd, scan pur-PyTorch (pas de kernel CUDA compilé)
    "mambairv2":     [9, 9, 9, 1, 1, 6, 9],    # MambaIRv2 (CVPR2025) — SSM attentif, plus lourd que v1, scan pur-PyTorch (pas de kernel CUDA compilé)
    "swin2sr_l":     [8, 7, 8, 4, 4, 7, 8],
    "swinir_l":      [8, 7, 8, 4, 4, 7, 8],
    # --- Profils ajoutés d'après bench Redux 2026-05-19 + type d'architecture ---
    # Format : [Netteté, Texture, Fidélité/PSNR, Vitesse, Légèreté_VRAM, Efficacité_Anime, Efficacité_Réaliste]
    # Testés directement en bench (données mesurées)
    "artcnn_r8f64":    [7, 6, 8, 9, 9, 6, 7],   # PSNR=49.44, 9.09 it/s
    "ditn_real":       [7, 7, 8, 8, 6, 5, 9],   # PSNR=51.09, 9.36 it/s, VRAM SMI=4.13 GB
    "esrgan_lite":     [6, 5, 6, 9, 9, 5, 7],   # PSNR=35.03, 9.35 it/s — GAN-style
    "gaterv3_s":       [7, 6, 7, 9, 8, 7, 7],   # 9.25 it/s, arch attention efficiente
    "lkfmixer_t":      [6, 6, 7, 9, 9, 7, 6],   # PSNR=42.65, 9.34 it/s
    "lmlt_tiny":       [6, 5, 7, 9, 9, 7, 6],   # PSNR=41.84, 9.32 it/s
    "man_tiny":        [7, 6, 7, 9, 9, 7, 6],   # PSNR=46.28, 9.25 it/s — différent de man !
    "rtmosr_l":        [6, 5, 6, 9, 9, 7, 6],   # 9.45 it/s, ultra-léger
    "rtmosr_ul":       [5, 4, 5, 10, 10, 7, 5], # ultra-ultra-light
    "sebica":          [6, 5, 7, 8, 9, 7, 6],   # PSNR=44.14, 8.69 it/s — bench mesuré
    "seemore_t":       [6, 6, 7, 8, 8, 6, 7],   # PSNR=43.81, 9.22 it/s
    "spanplus_s":      [6, 5, 7, 9, 9, 8, 5],   # PSNR=40.24, 9.41 it/s
    "spanplus_st":     [6, 5, 7, 9, 9, 8, 5],
    "spanplus_sts":    [6, 5, 7, 9, 9, 8, 5],
    "superultracompact": [4, 3, 5, 10, 10, 7, 4], # 8.33 it/s, VRAM=1.56 GB — minimal
    "ultracompact":    [5, 4, 5, 10, 10, 7, 4], # 9.18 it/s — compact plus léger
    "realplksr_tiny":  [7, 6, 7, 9, 9, 7, 7],   # 9.34 it/s, PLKSR famille
    "plksr_tiny":      [6, 6, 7, 9, 9, 7, 6],   # 9.39 it/s
    "sebica_mini":     [5, 4, 6, 10, 10, 6, 5], # plus petit que sebica
    # Variants dérivés des testés
    "artcnn_r8f48":    [6, 5, 7, 9, 10, 6, 6],
    "artcnn_r3f24":    [5, 4, 5, 10, 10, 5, 5], # plus petit, moins précis
    "lmlt_base":       [7, 6, 8, 7, 7, 7, 6],
    "lmlt_large":      [7, 7, 8, 5, 5, 7, 7],
    "lkfmixer_b":      [7, 6, 7, 6, 6, 7, 6],
    "lkfmixer_l":      [7, 7, 8, 5, 5, 7, 6],
    "gaterv3":         [7, 6, 7, 7, 7, 7, 7],   # version pleine taille
    "mosr":            [7, 6, 7, 7, 7, 7, 6],   # heavier mosr_t
    "realplksr_large": [8, 7, 9, 5, 5, 8, 8],
    "rcan_l":          [7, 6, 9, 4, 4, 8, 7],   # bigger rcan
    "rcan_unshuffle":  [6, 5, 8, 5, 5, 8, 6],   # rcan + pixel unshuffle
    # Transformers non-testés — dérivés des types connus
    "hat_s":           [8, 8, 9, 4, 4, 7, 9],
    "hat_m":           [8, 8, 9, 2, 3, 7, 9],
    # HAT/DAT avec i-LN (instance LayerNorm, arXiv 2504.06629) — même coût que les non-iLN
    "hat_iln_l":       [9, 8, 9, 2, 2, 7, 9],
    "hat_iln_l_aligned": [9, 8, 9, 2, 2, 7, 9],
    "hat_iln_m":       [8, 8, 9, 2, 3, 7, 9],
    "hat_iln_m_aligned": [8, 8, 9, 2, 3, 7, 9],
    "hat_iln_s":       [8, 8, 9, 4, 4, 7, 9],
    "dat_iln":         [8, 7, 9, 4, 3, 7, 9],
    "dat_iln_s":       [8, 7, 9, 4, 4, 7, 9],
    "dat_iln_2":       [8, 7, 9, 3, 3, 7, 9],
    "dat_iln_light":   [7, 6, 8, 6, 5, 7, 8],
    # DocRes (Restormer-style, restauration de document — deskew/nettoyage scan,
    # scale fixe 1x). Efficacité_Anime non pertinente (pas conçu pour l'anime) ;
    # Fidélité/PSNR et Efficacité_Réaliste priorisés (documents scannés réels).
    "docres_base":     [8, 6, 9, 4, 5, 2, 9],
    "docres_large":    [9, 7, 9, 2, 3, 2, 9],
    "drct_s":          [8, 7, 8, 4, 4, 6, 8],
    "drct_xl":         [9, 8, 9, 1, 1, 6, 9],
    "srformerv2":      [8, 7, 8, 4, 4, 7, 8],
    "srformer_light":  [7, 7, 7, 6, 6, 7, 7],  # ⚠️ crash Pascal sm_61 + PyTorch 2.7
    "swinir_s":        [7, 7, 8, 5, 5, 7, 7],  # alias swinir_small
    "swinir_m":        [7, 7, 8, 4, 5, 7, 8],  # alias swinir_medium
    "swin2sr_s":       [7, 7, 8, 6, 6, 7, 7],
    "swin2sr_m":       [7, 7, 8, 4, 4, 7, 8],
    "rgt_s":           [8, 8, 8, 3, 3, 7, 8],
    "moesr2":          [7, 6, 8, 5, 5, 7, 7],
    # Archs axés anime
    "realcugan":       [7, 6, 7, 8, 8, 9, 4],  # CUNet — excellente sur anime, limité réel
    # Archs restauration / vidéo
    "scunet_aaf6aa":   [8, 7, 7, 5, 5, 6, 8],  # SCUNet — débruitage/restauration
    "temporalspan":    [7, 6, 7, 7, 6, 7, 6],  # Vidéo — span temporel
    "temporalspanv2":  [7, 6, 8, 6, 6, 7, 6],
    "tscunet":         [7, 7, 8, 5, 5, 7, 7],
    "tfdat":           [8, 7, 8, 5, 5, 7, 8],  # Vidéo — successeur TSPANv2 (Kim2091), attention par fenêtre + flow léger
    "tfdatv2":         [9, 8, 9, 4, 4, 8, 9],  # Vidéo — TFDAT v2 : flow pyramidal + fusion à confiance (2x_bndl_animefilm_v3)
    # Archs expérimentaux (non benchmarkés)
    "cascadedgaze":    [7, 6, 8, 5, 5, 7, 7],
    "dwt":             [7, 6, 7, 7, 7, 7, 7],   # wavelet-guided
    "eimn_l":          [7, 6, 7, 7, 7, 7, 7],
    "elan":            [7, 7, 8, 5, 5, 6, 8],
    "emt":             [7, 7, 8, 5, 5, 7, 8],
    "escrealm":        [7, 6, 8, 6, 6, 7, 7],
    "escrealm_xl":     [8, 7, 8, 4, 4, 7, 8],
    "fdat":            [8, 7, 8, 5, 5, 7, 8],
    "grl_s":           [8, 7, 8, 5, 5, 7, 8],
    "grl_t":           [7, 6, 7, 7, 7, 7, 7],
    "hit_sir":         [7, 7, 8, 5, 5, 7, 7],
    "hit_sng":         [7, 7, 8, 5, 5, 7, 7],
    "metaflexnet":     [7, 6, 8, 5, 5, 7, 7],
    # ── AetherNet (Phhofm) — NeoSR, struct reparam, QAT support ─────────────
    "aether_mobile": [5, 5, 6, 10, 10, 5, 6],
    "aether_tiny":   [5, 5, 6, 10,  9, 5, 6],
    "aether_small":  [6, 6, 7,  8,  8, 6, 7],
    "aether_medium": [7, 7, 7,  7,  7, 7, 8],  # balanced, channel+attn
    "aether_large":  [7, 7, 8,  5,  6, 7, 8],  # spatial+channel attn
    "aether_pro":    [8, 7, 8,  5,  6, 7, 8],
    "aether_extreme":[8, 8, 9,  3,  4, 7, 9],
    # ── ParagonSR v1 (Phhofm) — conv-first, Magic Kernel Sharp upsampler ──────
    # Format : [Netteté, Texture, Fidélité/PSNR, Vitesse, Légèreté_VRAM, Efficacité_Anime, Efficacité_Réaliste]
    # Variants: nano < tiny < xs < s < m < l < xl (speed ↓, quality ↑)
    "paragonsr_nano":  [5, 5, 6, 10, 10, 5, 6],
    "paragonsr_tiny":  [6, 5, 6,  9,  9, 6, 6],
    "paragonsr_xs":    [6, 6, 7,  8,  8, 6, 7],
    "paragonsr_s":     [7, 6, 7,  7,  8, 7, 7],   # balanced (recommended)
    "paragonsr_m":     [7, 7, 8,  6,  7, 7, 7],
    "paragonsr_l":     [8, 7, 8,  5,  6, 7, 8],
    "paragonsr_xl":    [8, 8, 8,  4,  5, 7, 8],
    "paragonsr_anime": [7, 7, 7,  7,  8, 9, 5],   # specialized for anime/illustration
    # ── ParagonSR2 (Phhofm) — dual-path, selective attention, deployment-first ─
    "paragonsr2_realtime":   [5, 5, 6, 10, 10, 5, 6],
    "paragonsr2_stream":     [6, 6, 7,  8,  8, 6, 7],
    "paragonsr2_photo":      [7, 7, 7,  7,  7, 7, 8],  # balanced, photo focus
    "paragonsr2_pro":        [8, 7, 8,  5,  6, 7, 8],
    "paragonsr2_ultimate":   [8, 8, 9,  3,  4, 7, 9],  # flagship ~23M params
    "paragonsr2_ultimate_v2":[8, 8, 9,  3,  4, 7, 9],
    # ── HEART / NERVE (Phhofm, traiNNer-redux master) ────────────────────────────
    # Vitesse/VRAM mesurées (1080 Ti, scale 2, patch 64, batch 4, FP32, fwd+bwd) :
    # HEART 11x plus lent qu'OmniSR / 5,3x sa VRAM ; NERVE 5x plus rapide / 0,14x.
    # Colonnes qualité = estimation par analogie (HEART ≈ classe HAT-iLN, NERVE ≈ ResNet léger).
    "heart":                 [8, 8, 9,  1,  2, 7, 9],
    "nerve":                 [6, 5, 7,  8,  9, 7, 6],
    # PULSE (2026-11-26, 1080 Ti, scale 2, b2, FP32, générateur seul fwd+bwd) : patch 128
    # 2,7x (fast 4,5x) la vitesse d'entraînement de NERVE ; inférence 960x540 torch FP32
    # 17,6 fps (fast 27,4) contre 4,9 pour NERVE. Qualité = estimation (338k / 152k params).
    "pulse":                 [5, 4, 6, 10, 10, 7, 5],
    "pulse_fast":            [5, 4, 5, 10, 10, 7, 4],
    # WireSR : 0,52x la vitesse d'OmniSR, 1,45x sa VRAM (mesuré). MoTSR (vidéo, clip
    # 5 frames, stage joint) : 1,6x plus rapide, 0,25x la VRAM. Qualité = estimation.
    "wiresr":                [7, 7, 8,  4,  5, 7, 8],
    # FDAT-RD, scale 2 + unshuffle, bench fwd+bwd (GPU partiellement occupé) : small 0,87x la vitesse
    # d'OmniSR / 0,40x sa VRAM, medium 0,71x / 0,54x, large 0,32x / 1,23x. Training réel medium
    # (1080 Ti, patch 96, batch 4) : 1,64 it/s, 8,1 Go. Qualité = estimation (auteur : > FDAT sur l'anime).
    "fdat_rd_small":         [8, 7, 8,  7,  8, 8, 8],
    "fdat_rd_medium":        [8, 8, 9,  6,  7, 8, 9],
    "fdat_rd_large":         [9, 8, 9,  3,  5, 8, 9],
    "motsr":                 [7, 6, 8,  8,  9, 8, 7],
    # WSR / DUAL (Rift73) : estimation provisoire, à recalibrer sur un vrai training.
    # DUAL light mesuré (générateur seul, b6 LQ128) : ~13x plus lent que NERVE.
    "wsr_mobile":            [5, 4, 5,  9, 10, 6, 4],
    "wsr_superultracompact": [5, 5, 6,  9,  9, 7, 5],
    "wsr_ultracompact":      [6, 5, 7,  8,  9, 7, 6],
    "wsr_compact":           [7, 6, 7,  7,  8, 7, 7],
    "wsr":                   [7, 7, 8,  6,  7, 8, 7],
    "dual_light":            [8, 7, 8,  3,  5, 8, 8],
    "dual_xs":               [8, 8, 8,  2,  4, 8, 8],
    "dual_s":                [8, 8, 9,  2,  3, 8, 9],
    "dual_m":                [9, 8, 9,  1,  3, 8, 9],
    "dual_l":                [9, 8, 9,  1,  2, 8, 9],
    "dual_xl":               [9, 9, 9,  1,  1, 8, 9],
}

REDUX_LOSS_INFO = {
    "l1loss": {"loss_weight": 1.0, "reduction": "mean"},
    "mseloss": {"loss_weight": 1.0, "reduction": "mean"},
    "charbonnierloss": {"loss_weight": 1.0, "reduction": "mean", "eps": 1e-12},
    "perceptualloss": {"loss_weight": 1.0, "layer_weights": "dict(conv5_4=1)", "criterion": "l1"},
    "perceptualanimeloss": {"loss_weight": 1.0, "criterion": "l1"},
    "perceptualfp16loss": {"loss_weight": 1.0, "criterion": "charbonnier", "w_lambda": 0.01},
    "linedistillerloss": {"loss_weight": 1.0, "criterion": "l1", "debug": "false"},
    "aesoploss": {"loss_weight": 1.0, "criterion": "charbonnier"},
    "bcewithlogitsdiceloss": {"loss_weight": 1.0, "weight_bce": 1.0, "weight_dice": 1.0, "eps": 1e-06},
    "ganloss": {"loss_weight": 1.0, "gan_type": "vanilla", "real_label_val": 1.0, "fake_label_val": 0.0},
    "multiscaleganloss": {"loss_weight": 1.0, "gan_type": "vanilla", "real_label_val": 1.0, "fake_label_val": 0.0},
    "adistsloss": {"loss_weight": 1.0, "window_size": 21},
    "distsloss": {"loss_weight": 1.0, "as_loss": "true"},
    "mssimloss": {"loss_weight": 1.0, "channels": 3, "test_y_channel": "true"},
    "ssimloss": {"loss_weight": 1.0, "channels": 3, "test_y_channel": "true"},
    "ffloss": {"loss_weight": 1.0, "alpha": 1.0},
    "fftloss": {"loss_weight": 1.0},
    "colorloss": {"loss_weight": 1.0, "criterion": "l1"},
    "averageloss": {"loss_weight": 1.0, "criterion": "l1"},
    "bicubicloss": {"loss_weight": 1.0, "criterion": "l1"},
    "contextualloss": {"loss_weight": 1.0, "use_vgg": "true", "layer_weights": "dict(conv4_4=1)"},
    "ldlloss": {"loss_weight": 1.0, "criterion": "l1"},
    "lumaloss": {"loss_weight": 1.0, "criterion": "l1"},
    "gradientvarianceloss": {"loss_weight": 1.0, "patch_size": 16},
    "huberloss": {"loss_weight": 1.0, "delta": 1.0},
    "kldivloss": {"loss_weight": 1.0},
    "consistent_loss": {"loss_weight": 1.0, "criterion": "l1"},
    "palette_matching_loss": {"loss_weight": 1.0},
    "sparkloss": {"loss_weight": 0.2, "criterion": "fd", "path": "null", "phase_weight": 1.0, "max_score": 50.0},
}

# --- LISTE COMPLETE ARCHITECTURES REDUX ---
def _lsm_fields(width, depth, heads, state, mlp_ratio):
    return [
        {"label": "Embed Dim", "key": "embed_dim", "default": width, "tip_key": "lsm_embed_dim"},
        {"label": "Depth", "key": "depth", "default": str(depth), "tip_key": "lsm_depth"},
        {"label": "Num Heads", "key": "num_heads", "default": str([heads] * len(depth)),
         "tip_key": "lsm_num_heads"},
        {"label": "D State", "key": "d_state", "default": state, "tip_key": "lsm_d_state"},
        {"label": "MLP Ratio", "key": "mlp_ratio", "default": mlp_ratio, "tip_key": "lsm_mlp_ratio"},
        {"label": "Split Size", "key": "split_size", "default": "[8, 32]", "tip_key": "lsm_split_size"},
        {"label": "Resi Connection", "key": "resi_connection", "default": "1conv",
         "type": "combobox", "choices": ["1conv", "3conv"], "tip_key": "lsm_resi_connection"},
    ]


REDUX_ARCH_FIELDS = {
    "lsm_light": _lsm_fields(60, [6] * 4, 4, 16, 1.0),
    "lsm_s": _lsm_fields(180, [5] * 6, 5, 32, 2.0),
    "lsm": _lsm_fields(180, [5] * 8, 5, 32, 2.0),
    # ATD
    "atd": [{"label": "Embed Dim", "key": "embed_dim", "default": 210}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]"}, {"label": "Category Size", "key": "category_size", "default": 256}],
    "atd_light": [{"label": "Embed Dim", "key": "embed_dim", "default": 48}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6]"}, {"label": "Category Size", "key": "category_size", "default": 128}],
    
    # ArtCNN
    "artcnn_r16f96": [{"label": "Filters", "key": "filters", "default": 96}, {"label": "Blocks", "key": "n_block", "default": 16}],
    "artcnn_r8f64": [{"label": "Filters", "key": "filters", "default": 64}, {"label": "Blocks", "key": "n_block", "default": 8}],
    "artcnn_r8f48": [{"label": "Filters", "key": "filters", "default": 48}, {"label": "Blocks", "key": "n_block", "default": 8}],
    "artcnn_r3f24": [{"label": "Filters", "key": "filters", "default": 24}, {"label": "Blocks", "key": "n_block", "default": 3}],
    
    # AutoEncoder / Misc
    "autoencoder": [{"label": "NF", "key": "nf", "default": 64}],
    "cascadedgaze": [{"label": "Width", "key": "width", "default": 60}, {"label": "Middle Blk", "key": "middle_blk_num", "default": 10}],
    
    # CRAFT
    "craft": [{"label": "Window", "key": "window_size", "default": 16}, {"label": "Embed Dim", "key": "embed_dim", "default": 48}, {"label": "Depths", "key": "depths", "default": "[2, 2, 2, 2]"}],
    
    # DAT
    "dat": [{"label": "Img Size", "key": "img_size", "default": 64}, {"label": "Split Size", "key": "split_size", "default": "[8, 32]"}, {"label": "Depth", "key": "depth", "default": "[6, 6, 6, 6, 6, 6]"}, {"label": "Embed Dim", "key": "embed_dim", "default": 180}],
    "dat_2": [{"label": "Split Size", "key": "split_size", "default": "[8, 32]"}, {"label": "Depth", "key": "depth", "default": "[6, 6, 6, 6, 6, 6]"}, {"label": "Expansion", "key": "expansion_factor", "default": 2}],
    "dat_light": [{"label": "Embed Dim", "key": "embed_dim", "default": 60}, {"label": "Depth", "key": "depth", "default": "[18]"}],
    "dat_s": [{"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Split Size", "key": "split_size", "default": "[8, 16]"}],
    # DAT avec i-LN (instance LayerNorm, arXiv 2504.06629) — mêmes params que DAT non-iLN
    "dat_iln": [{"label": "Img Size", "key": "img_size", "default": 64}, {"label": "Split Size", "key": "split_size", "default": "[8, 32]"}, {"label": "Depth", "key": "depth", "default": "[6, 6, 6, 6, 6, 6]"}, {"label": "Embed Dim", "key": "embed_dim", "default": 180}],
    "dat_iln_s": [{"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Split Size", "key": "split_size", "default": "[8, 16]"}],
    "dat_iln_2": [{"label": "Split Size", "key": "split_size", "default": "[8, 32]"}, {"label": "Depth", "key": "depth", "default": "[6, 6, 6, 6, 6, 6]"}, {"label": "Expansion", "key": "expansion_factor", "default": 2}],
    "dat_iln_light": [{"label": "Embed Dim", "key": "embed_dim", "default": 60}, {"label": "Depth", "key": "depth", "default": "[18]"}],

    # DocRes (Restormer-style document restoration) — params réels docres_arch.py
    "docres_base": [{"label": "Dim", "key": "dim", "default": 48}, {"label": "Num Blocks", "key": "num_blocks", "default": "[2, 3, 3, 4]"}, {"label": "Refinement Blocks", "key": "num_refinement_blocks", "default": 4}, {"label": "Heads", "key": "heads", "default": "[1, 2, 4, 8]"}, {"label": "FFN Expansion", "key": "ffn_expansion_factor", "default": 2.66}],
    "docres_large": [{"label": "Dim", "key": "dim", "default": 64}, {"label": "Num Blocks", "key": "num_blocks", "default": "[3, 4, 4, 6]"}, {"label": "Refinement Blocks", "key": "num_refinement_blocks", "default": 6}, {"label": "Heads", "key": "heads", "default": "[2, 4, 8, 16]"}, {"label": "FFN Expansion", "key": "ffn_expansion_factor", "default": 2.66}],

    # DCTLSA & DIS
    "dctlsa": [{"label": "NF", "key": "nf", "default": 55}, {"label": "Num Modules", "key": "num_modules", "default": 6}],
    "dis_balanced": [{"label": "Num Feat", "key": "num_features", "default": 32}, {"label": "Num Blocks", "key": "num_blocks", "default": 12}],
    "dis_fast": [{"label": "Num Feat", "key": "num_features", "default": 32}, {"label": "Num Blocks", "key": "num_blocks", "default": 8}],

    # Mamba — ports csguoh/MambaIR (scan pur-PyTorch vendored, pas de dépendance mamba_ssm/CUDA à compiler)
    "mambair": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 96, "tip_key": "mambair_embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6]", "tip_key": "mambair_depths"},
        {"label": "D State", "key": "d_state", "default": 16, "tip_key": "mambair_d_state"},
        {"label": "MLP Ratio", "key": "mlp_ratio", "default": 2.0, "tip_key": "mambair_mlp_ratio"},
        {"label": "Upsampler", "key": "upsampler", "default": "pixelshuffle",
         "type": "combobox", "choices": ["pixelshuffle", "pixelshuffledirect", "nearest+conv"],
         "tip_key": "mambair_upsampler"},
        {"label": "Resi Connection", "key": "resi_connection", "default": "1conv",
         "type": "combobox", "choices": ["1conv", "3conv"], "tip_key": "mambair_resi"},
    ],
    "mambairv2": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 48, "tip_key": "mambairv2_embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[5, 5, 5, 5]", "tip_key": "mambairv2_depths"},
        {"label": "Num Heads", "key": "num_heads", "default": "[4, 4, 4, 4]", "tip_key": "mambairv2_num_heads"},
        {"label": "D State", "key": "d_state", "default": 8, "tip_key": "mambairv2_d_state"},
        {"label": "Window Size", "key": "window_size", "default": 16, "tip_key": "mambairv2_window"},
        {"label": "Inner Rank", "key": "inner_rank", "default": 32, "tip_key": "mambairv2_inner_rank"},
        {"label": "Num Tokens", "key": "num_tokens", "default": 64, "tip_key": "mambairv2_num_tokens"},
        {"label": "ConvFFN Kernel", "key": "convffn_kernel_size", "default": 5, "tip_key": "mambairv2_convffn_kernel"},
        {"label": "MLP Ratio", "key": "mlp_ratio", "default": 1.5, "tip_key": "mambairv2_mlp_ratio"},
        {"label": "Upsampler", "key": "upsampler", "default": "pixelshuffledirect",
         "type": "combobox", "choices": ["pixelshuffledirect", "pixelshuffle", "nearest+conv"],
         "tip_key": "mambairv2_upsampler"},
        {"label": "Resi Connection", "key": "resi_connection", "default": "1conv",
         "type": "combobox", "choices": ["1conv", "3conv"], "tip_key": "mambairv2_resi"},
    ],
    "dwmamba": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 48, "tip_key": "dwmamba_width"},
        {"label": "Depths", "key": "depths", "default": "[2, 2, 2, 2]", "tip_key": "dwmamba_depths"},
        {"label": "Num Heads", "key": "num_heads", "default": "[4, 4, 4, 4]", "tip_key": "dwmamba_heads"},
        {"label": "D State", "key": "d_state", "default": 8, "tip_key": "dwmamba_state"},
        {"label": "Window Size", "key": "window_size", "default": 16, "tip_key": "dwmamba_window"},
        {"label": "Inner Rank", "key": "inner_rank", "default": 32, "tip_key": "dwmamba_rank"},
        {"label": "Num Tokens", "key": "num_tokens", "default": 64, "tip_key": "dwmamba_tokens"},
        {"label": "ConvFFN Kernel", "key": "convffn_kernel_size", "default": 5, "tip_key": "dwmamba_kernel"},
        {"label": "MLP Ratio", "key": "mlp_ratio", "default": 2.0, "tip_key": "dwmamba_ratio"},
        {"label": "Upsampler", "key": "upsampler", "default": "pixelshuffledirect", "type": "combobox",
         "choices": ["pixelshuffledirect", "pixelshuffle", "nearest+conv", "conv"], "tip_key": "dwmamba_upsampler"},
        {"label": "Resi Connection", "key": "resi_connection", "default": "1conv", "type": "combobox",
         "choices": ["1conv", "3conv"], "tip_key": "dwmamba_residual"},
    ],
    **{name: [
        {"label": "Feat Channels", "key": "feature_channels", "default": width, "tip_key": "spanv2_width"},
        {"label": "Bias", "key": "bias", "default": "false", "type": "combobox",
         "choices": ["false", "true"], "tip_key": "spanv2_bias"},
    ] for name, width in (("spanv2", 32), ("spanv2_f48", 48))},

    # ── HEART / NERVE (Phhofm, traiNNer-redux master) — defaults = official templates ──
    "heart": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 180, "tip_key": "embed_dim"},
        {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]", "tip_key": "heart_depths"},
        {"label": "Num Heads", "key": "num_heads", "default": "[6, 6, 6, 6, 6, 6]", "tip_key": "heart_num_heads"},
        {"label": "Window Size", "key": "window_size", "default": 32, "tip_key": "heart_window_size"},
        {"label": "Attention Freq", "key": "attention_freq", "default": 2, "tip_key": "heart_attention_freq"},
    ],
    "nerve": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "nerve_dim"},
        {"label": "N Blocks", "key": "n_blocks", "default": 24, "tip_key": "nerve_n_blocks"},
    ],
    **{name: [
        {"label": "Embed Dim", "key": "embed_dim", "default": 48, "tip_key": "ucan_embed_dim"},
        {"label": "Depth", "key": "depth", "default": depth, "tip_key": "ucan_depth"},
        {"label": "Window Size", "key": "window_size", "default": 16, "tip_key": "ucan_window"},
        {"label": "Conv Depth", "key": "conv_depth", "default": 5, "tip_key": "ucan_conv_depth"},
        {"label": "MLP Ratio", "key": "mlp_ratio", "default": 1.0, "tip_key": "ucan_mlp_ratio"},
        {"label": "Checkpoint", "key": "use_checkpoint", "default": "false", "type": "combobox",
         "choices": ["false", "true"], "tip_key": "ucan_checkpoint"},
    ] for name, depth in (("ucan", 4), ("ucan_l", 6))},
    # ── WireSR (CF2lter) — anti-aliasing / structures fines ; défauts = constructeur auteur ──
    "wiresr": [
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "wiresr_dim"},
        {"label": "N Blocks", "key": "n_blocks", "default": 24, "tip_key": "wiresr_n_blocks"},
        {"label": "Stripe Kernel", "key": "stripe_kernel", "default": 61, "tip_key": "wiresr_stripe"},
        {"label": "Diag Kernel", "key": "diag_kernel", "default": 17, "tip_key": "wiresr_diag"},
        {"label": "Attn Every", "key": "attn_every", "default": 5, "tip_key": "wiresr_attn_every"},
        {"label": "Upsampler", "key": "upsampler", "default": "pixelshuffle", "type": "combobox",
         "choices": ["pixelshuffle", "pixelshuffledirect", "nearest+conv", "dysample", "conv"],
         "tip_key": "upsampler"},
    ],
    # ── MoTSR (xyether, MIT) — vidéo 2x, 5 frames + retours récurrents ──────────────
    "motsr": [
        {"label": "Étape", "label_en": "Stage", "key": "stage", "default": "joint", "type": "combobox",
         "choices": ["joint", "partial", "bootstrap"], "tip_key": "motsr_stage"},
        {"label": "Blocs dégelés", "label_en": "Unfrozen Blocks", "key": "unfreeze_last_blocks",
         "default": 6, "tip_key": "motsr_unfreeze"},
        {"label": "Dim", "key": "dim", "default": 64, "tip_key": "motsr_dim"},
        {"label": "N Blocks", "key": "n_block", "default": 24, "tip_key": "motsr_n_block"},
        {"label": "Temporal Dim", "key": "temporal_dim", "default": 32, "tip_key": "motsr_temporal_dim"},
        {"label": "Feedback Dim", "key": "feedback_dim", "default": 32, "tip_key": "motsr_feedback_dim"},
    ],

    # DITN
    "ditn_real": [{"label": "Dim", "key": "dim", "default": 60}, {"label": "ITL Blocks", "key": "ITL_blocks", "default": 4}],
    
    # DRCT
    "drct": [{"label": "Window", "key": "window_size", "default": 16}, {"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]"}],
    "drct_l": [{"label": "Window", "key": "window_size", "default": 16}, {"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6]"}],
    "drct_xl": [{"label": "Window", "key": "window_size", "default": 16}, {"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6]"}],
    
    # DWT
    "dwt": [{"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]"}, {"label": "Window", "key": "window_size", "default": 16}],
    "dwt_s": [{"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]"}, {"label": "Window", "key": "window_size", "default": 8}],
    
    # EIMN & ELAN
    "eimn_a": [{"label": "Embed Dims", "key": "embed_dims", "default": 64}, {"label": "Num Stages", "key": "num_stages", "default": 14}],
    "eimn_l": [{"label": "Embed Dims", "key": "embed_dims", "default": 64}, {"label": "Num Stages", "key": "num_stages", "default": 16}],
    "elan": [{"label": "M Elan", "key": "m_elan", "default": 36}, {"label": "C Elan", "key": "c_elan", "default": 180}],
    "elan_light": [{"label": "M Elan", "key": "m_elan", "default": 24}, {"label": "C Elan", "key": "c_elan", "default": 60}],
    
    # EMT & ESCRealM
    "emt": [{"label": "Dim", "key": "dim", "default": 60}, {"label": "N Blocks", "key": "n_blocks", "default": 6}, {"label": "N GTLs", "key": "n_GTLs", "default": 2}],
    "escrealm": [{"label": "Dim", "key": "dim", "default": 64}, {"label": "Blocks", "key": "n_blocks", "default": 10}, {"label": "Window", "key": "window_size", "default": 32}],
    "escrealm_xl": [{"label": "Dim", "key": "dim", "default": 128}, {"label": "Blocks", "key": "n_blocks", "default": 16}, {"label": "Window", "key": "window_size", "default": 32}],
    
    # FDAT
    "fdat": [{"label": "Embed Dim", "key": "embed_dim", "default": 120}, {"label": "Groups", "key": "num_groups", "default": 4}],
    "fdat_light": [{"label": "Embed Dim", "key": "embed_dim", "default": 108}, {"label": "Groups", "key": "num_groups", "default": 3}],
    "fdat_xl": [{"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Groups", "key": "num_groups", "default": 6}],
    
    # FlexNet
    "flexnet": [{"label": "Dim", "key": "dim", "default": 64}, {"label": "Window", "key": "window_size", "default": 8}, {"label": "Blocks", "key": "num_blocks", "default": "[6, 6, 6, 6, 6, 6]"}],
    "metaflexnet": [{"label": "Dim", "key": "dim", "default": 64}, {"label": "Blocks", "key": "num_blocks", "default": "[4, 6, 6, 8]"}],
    
    # GRL
    "grl_b": [{"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Depths", "key": "depths", "default": "[4, 4, 8, 8, 8, 4, 4]"}, {"label": "Window", "key": "window_size", "default": 32}],
    "grl_s": [{"label": "Embed Dim", "key": "embed_dim", "default": 128}, {"label": "Depths", "key": "depths", "default": "[4, 4, 4, 4]"}],
    "grl_t": [{"label": "Embed Dim", "key": "embed_dim", "default": 64}, {"label": "Depths", "key": "depths", "default": "[4, 4, 4, 4]"}],
    
    # GateRV3
    "gaterv3": [{"label": "Dim", "key": "dim", "default": 32}, {"label": "Latent", "key": "num_latent", "default": 8}],
    
    # HAT
    "hat_l": [{"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6]"}],
    "hat_m": [{"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]"}],
    "hat_s": [{"label": "Embed Dim", "key": "embed_dim", "default": 144}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]"}],
    # HAT avec i-LN (instance LayerNorm, arXiv 2504.06629) — mêmes params que HAT non-iLN
    "hat_iln_l": [{"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6]"}],
    "hat_iln_l_aligned": [{"label": "Embed Dim", "key": "embed_dim", "default": 192}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6]"}],
    "hat_iln_m": [{"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]"}],
    "hat_iln_m_aligned": [{"label": "Embed Dim", "key": "embed_dim", "default": 192}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]"}],
    "hat_iln_s": [{"label": "Embed Dim", "key": "embed_dim", "default": 144}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]"}],
    
    # HiT
    "hit_sir": [{"label": "Embed Dim", "key": "embed_dim", "default": 60}, {"label": "Base Win", "key": "base_win_size", "default": "[8, 8]"}],
    "hit_sng": [{"label": "Embed Dim", "key": "embed_dim", "default": 60}, {"label": "Base Win", "key": "base_win_size", "default": "[8, 8]"}],
    
    # LKF
    "lkfmixer_b": [{"label": "Channels", "key": "channels", "default": 48}, {"label": "Blocks", "key": "num_block", "default": 8}],
    "lkfmixer_l": [{"label": "Channels", "key": "channels", "default": 64}, {"label": "Blocks", "key": "num_block", "default": 12}],
    "lkfmixer_t": [{"label": "Channels", "key": "channels", "default": 40}, {"label": "Blocks", "key": "num_block", "default": 6}],
    
    # LMLT
    "lmlt_base": [{"label": "Dim", "key": "dim", "default": 60}, {"label": "Blocks", "key": "n_blocks", "default": 8}],
    "lmlt_large": [{"label": "Dim", "key": "dim", "default": 84}, {"label": "Blocks", "key": "n_blocks", "default": 8}],
    "lmlt_tiny": [{"label": "Dim", "key": "dim", "default": 36}, {"label": "Blocks", "key": "n_blocks", "default": 8}],
    
    # MAN
    "man": [{"label": "N Feats", "key": "n_feats", "default": 180}, {"label": "N ResBlocks", "key": "n_resblocks", "default": 36}],
    "man_light": [{"label": "N Feats", "key": "n_feats", "default": 60}, {"label": "N ResBlocks", "key": "n_resblocks", "default": 24}],
    "man_tiny": [{"label": "N Feats", "key": "n_feats", "default": 48}, {"label": "N ResBlocks", "key": "n_resblocks", "default": 5}],
    
    # MetaGAN & MoESR
    "metagan3": [{"label": "Dims", "key": "dims", "default": "[64, 128, 192, 256]"}, {"label": "Blocks", "key": "blocks", "default": "[2, 3, 5, 2]"}],
    "moesr2": [{"label": "Dim", "key": "dim", "default": 64}, {"label": "N Blocks", "key": "n_blocks", "default": 9}],
    
    # MoSR & MoSRv2
    "mosr": [{"label": "Dim", "key": "dim", "default": 64}, {"label": "N Block", "key": "n_block", "default": 24}],
    "mosr_t": [{"label": "Dim", "key": "dim", "default": 48}, {"label": "N Block", "key": "n_block", "default": 5}],
    "mosrv2": [{"label": "Dim", "key": "dim", "default": 64}, {"label": "N Block", "key": "n_block", "default": 24}],
    
    # OmniSR & PLKSR
    "omnisr": [{"label": "Num Feat", "key": "num_feat", "default": 64}, {"label": "Window", "key": "window_size", "default": 8}],
    "plksr": [{"label": "Dim", "key": "dim", "default": 64}, {"label": "N Blocks", "key": "n_blocks", "default": 28}, {"label": "Kernel", "key": "kernel_size", "default": 17}],
    "plksr_tiny": [{"label": "Dim", "key": "dim", "default": 64}, {"label": "N Blocks", "key": "n_blocks", "default": 12}, {"label": "Kernel", "key": "kernel_size", "default": 13}],
    
    # RCAN
    "rcan": [{"label": "N ResGroups", "key": "n_resgroups", "default": 10}, {"label": "N ResBlocks", "key": "n_resblocks", "default": 20}, {"label": "N Feats", "key": "n_feats", "default": 64}],
    "rcan_l": [{"label": "N ResGroups", "key": "n_resgroups", "default": 10}, {"label": "N ResBlocks", "key": "n_resblocks", "default": 20}, {"label": "N Feats", "key": "n_feats", "default": 96}],
    "rcan_unshuffle": [{"label": "N ResGroups", "key": "n_resgroups", "default": 10}, {"label": "N Feats", "key": "n_feats", "default": 64}, {"label": "Unshuffle", "key": "unshuffle_mod", "default": "true"}],
    
    # RGT
    "rgt": [{"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Depths", "key": "depth", "default": "[6, 6, 6, 6, 6, 6, 6, 6]"}],
    "rgt_s": [{"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Depths", "key": "depth", "default": "[6, 6, 6, 6, 6, 6]"}],
    
    # ESRGAN (RRDB)
    "esrgan": [{"label": "Num Feat", "key": "num_filters", "default": 64}, {"label": "Num Blocks", "key": "num_blocks", "default": 23}, {"label": "Pixel Unshuffle", "key": "use_pixel_unshuffle", "default": "true"}],
    "esrgan_lite": [{"label": "Num Feat", "key": "num_filters", "default": 32}, {"label": "Num Blocks", "key": "num_blocks", "default": 12}],
    
    # RTMoSR
    "rtmosr": [{"label": "Dim", "key": "dim", "default": 32}, {"label": "N Blocks", "key": "n_blocks", "default": 2}, {"label": "Expansion", "key": "ffn_expansion", "default": 2}],
    "rtmosr_l": [{"label": "Dim", "key": "dim", "default": 32}, {"label": "N Blocks", "key": "n_blocks", "default": 2}, {"label": "Unshuffle", "key": "unshuffle_mod", "default": "true"}],
    
    # RealPLKSR
    "realplksr": [{"label": "Dim", "key": "dim", "default": 64}, {"label": "N Blocks", "key": "n_blocks", "default": 28}, {"label": "Kernel", "key": "kernel_size", "default": 17}, {"label": "Layer Norm", "key": "layer_norm", "default": "true"}],
    "realplksr_large": [{"label": "Dim", "key": "dim", "default": 96}, {"label": "N Blocks", "key": "n_blocks", "default": 28}, {"label": "Kernel", "key": "kernel_size", "default": 17}],
    
    # SMoSR — Self Modulate Super-Resolution (umzi2, MIT)
    "smosr": [
        {"label": "Dim", "key": "dim", "default": 48, "tip_key": "smosr_dim"},
        {"label": "N Mid Blocks", "key": "n_mb", "default": 3, "tip_key": "smosr_n_mb"},
        {"label": "Rep (reparameterization)", "key": "rep", "default": "false",
         "type": "combobox", "choices": ["false", "true"], "tip_key": "smosr_rep"},
        {"label": "Upsampler", "key": "upsampler", "default": "pixelshuffledirect",
         "type": "combobox", "choices": ["pixelshuffledirect", "pixelshuffle", "nearest+conv", "dysample", "pa_up", "conv"],
         "tip_key": "upsampler"},
        {"label": "Upsamp Mid Dim", "key": "upsampler_mid_dim", "default": 32, "tip_key": "smosr_upsampler_mid_dim"},
    ],

    # GFISRv2 (Gated FFT-Inspired SR v2)
    "gfisrv2": [
        {"label": "Dim", "key": "dim", "default": 48, "tip_key": "gfisrv2_dim"},
        {"label": "N Blocks", "key": "n_blocks", "default": 24, "tip_key": "gfisrv2_n_blocks"},
        {"label": "Upsampler", "key": "upsampler", "default": "pixelshuffledirect",
         "type": "combobox",
         "choices": ["pixelshuffledirect", "pixelshuffle", "nearest+conv", "dysample", "transpose+conv", "pa_up"],
         "tip_key": "upsampler"},
        {"label": "Mid Dim", "key": "mid_dim", "default": 32, "tip_key": "gfisrv2_mid_dim"},
    ],
    "figsr": [
        {"label": "Dim", "key": "dim", "default": 48, "tip_key": "figsr_dim"},
        {"label": "N Blocks", "key": "n_blocks", "default": 24, "tip_key": "figsr_n_blocks"},
        {"label": "Expansion Ratio", "key": "expansion_ratio", "default": 2.6667, "tip_key": "figsr_expansion_ratio"},
        {"label": "Upsampler", "key": "upsampler", "default": "pixelshuffledirect",
         "type": "combobox",
         "choices": ["pixelshuffledirect", "pixelshuffle", "nearest+conv", "dysample", "transpose+conv", "pa_up", "lda"],
         "tip_key": "upsampler"},
        {"label": "Mid Dim", "key": "mid_dim", "default": 32, "tip_key": "figsr_mid_dim"},
        {"label": "GC (Groups)", "key": "gc", "default": 8, "tip_key": "figsr_gc"},
        {"label": "Square Kernel", "key": "square_kernel_size", "default": 13, "tip_key": "figsr_square_kernel_size"},
        {"label": "Band Kernel", "key": "band_kernel_size", "default": 17, "tip_key": "figsr_band_kernel_size"},
    ],

    # ── ParagonSR v1 (Phhofm) — conv-first, Magic Kernel Sharp upsampler ──────────────────
    # Params shown are factory defaults — overridable via **kwargs passed to ParagonSR().
    # [num_feat, num_groups, num_blocks, ffn_expansion] — same fields for all variants.
    "paragonsr_nano":  [{"label": "Num Feat", "key": "num_feat", "default": 24}, {"label": "Num Groups", "key": "num_groups", "default": 3}, {"label": "Blocks/Group", "key": "num_blocks", "default": 2}, {"label": "FFN Expansion", "key": "ffn_expansion", "default": 1.5}],
    "paragonsr_tiny":  [{"label": "Num Feat", "key": "num_feat", "default": 32}, {"label": "Num Groups", "key": "num_groups", "default": 3}, {"label": "Blocks/Group", "key": "num_blocks", "default": 2}, {"label": "FFN Expansion", "key": "ffn_expansion", "default": 2.0}],
    "paragonsr_xs":    [{"label": "Num Feat", "key": "num_feat", "default": 48}, {"label": "Num Groups", "key": "num_groups", "default": 4}, {"label": "Blocks/Group", "key": "num_blocks", "default": 4}, {"label": "FFN Expansion", "key": "ffn_expansion", "default": 2.0}],
    "paragonsr_s":     [{"label": "Num Feat", "key": "num_feat", "default": 64}, {"label": "Num Groups", "key": "num_groups", "default": 6}, {"label": "Blocks/Group", "key": "num_blocks", "default": 6}, {"label": "FFN Expansion", "key": "ffn_expansion", "default": 2.0}],
    "paragonsr_m":     [{"label": "Num Feat", "key": "num_feat", "default": 96}, {"label": "Num Groups", "key": "num_groups", "default": 8}, {"label": "Blocks/Group", "key": "num_blocks", "default": 8}, {"label": "FFN Expansion", "key": "ffn_expansion", "default": 2.0}],
    "paragonsr_l":     [{"label": "Num Feat", "key": "num_feat", "default": 128}, {"label": "Num Groups", "key": "num_groups", "default": 10}, {"label": "Blocks/Group", "key": "num_blocks", "default": 10}, {"label": "FFN Expansion", "key": "ffn_expansion", "default": 2.0}],
    "paragonsr_xl":    [{"label": "Num Feat", "key": "num_feat", "default": 160}, {"label": "Num Groups", "key": "num_groups", "default": 12}, {"label": "Blocks/Group", "key": "num_blocks", "default": 12}, {"label": "FFN Expansion", "key": "ffn_expansion", "default": 2.0}],
    "paragonsr_anime": [{"label": "Num Feat", "key": "num_feat", "default": 28}, {"label": "Num Groups", "key": "num_groups", "default": 2}, {"label": "Blocks/Group", "key": "num_blocks", "default": 3}, {"label": "FFN Expansion", "key": "ffn_expansion", "default": 1.5}],

    # ── ParagonSR2 (Phhofm) — dual-path, selective attention, deployment-first ──────────
    # detail_gain: initial gain for learned detail path (learnable param). Tweak for more/less texture.
    "paragonsr2_realtime":   [{"label": "Num Feat", "key": "num_feat", "default": 16},  {"label": "Groups", "key": "num_groups", "default": 1}, {"label": "Blocks/Group", "key": "num_blocks", "default": 3}, {"label": "Detail Gain", "key": "detail_gain", "default": 0.05}],
    "paragonsr2_stream":     [{"label": "Num Feat", "key": "num_feat", "default": 32},  {"label": "Groups", "key": "num_groups", "default": 2}, {"label": "Blocks/Group", "key": "num_blocks", "default": 3}, {"label": "Detail Gain", "key": "detail_gain", "default": 0.1}],
    "paragonsr2_photo":      [{"label": "Num Feat", "key": "num_feat", "default": 64},  {"label": "Groups", "key": "num_groups", "default": 4}, {"label": "Blocks/Group", "key": "num_blocks", "default": 4}, {"label": "Detail Gain", "key": "detail_gain", "default": 0.1}],
    "paragonsr2_pro":        [{"label": "Num Feat", "key": "num_feat", "default": 64},  {"label": "Groups", "key": "num_groups", "default": 6}, {"label": "Blocks/Group", "key": "num_blocks", "default": 6}, {"label": "Detail Gain", "key": "detail_gain", "default": 0.1}],
    "paragonsr2_ultimate":   [{"label": "Num Feat", "key": "num_feat", "default": 180}, {"label": "Groups", "key": "num_groups", "default": 8}, {"label": "Blocks/Group", "key": "num_blocks", "default": 8}, {"label": "Detail Gain", "key": "detail_gain", "default": 0.1}],
    "paragonsr2_ultimate_v2":[{"label": "Num Feat", "key": "num_feat", "default": 180}, {"label": "Groups", "key": "num_groups", "default": 8}, {"label": "Blocks/Group", "key": "num_blocks", "default": 8}, {"label": "Detail Gain", "key": "detail_gain", "default": 0.1}],

    # SAFMN & SCUNet
    "safmn": [{"label": "Dim", "key": "dim", "default": 36}, {"label": "N Blocks", "key": "n_blocks", "default": 8}],
    "safmn_l": [{"label": "Dim", "key": "dim", "default": 128}, {"label": "N Blocks", "key": "n_blocks", "default": 16}],
    "scunet_aaf6aa": [{"label": "Dim", "key": "dim", "default": 64}, {"label": "Residual", "key": "residual", "default": "true"}],
    
    # SPAN / SpanF / SpanC
    "span": [{"label": "Feat Channels", "key": "feature_channels", "default": 52}, {"label": "Norm", "key": "norm", "default": "false"}],
    "span_s": [{"label": "Feat Channels", "key": "feature_channels", "default": 48}, {"label": "Norm", "key": "norm", "default": "false"}],
    "span_f32": [{"label": "Feat Channels", "key": "feature_channels", "default": 32}],
    "spanf": [
        {"label": "Feat Channels", "key": "feature_channels", "default": 32, "tip_key": "feature_channels"},
    ],
    "spanpp": [
        {"label": "Feat Channels", "key": "feature_channels", "default": 48, "tip_key": "feature_channels"},
        {"label": "Scale List", "key": "scale_list", "default": "(2, 4)", "tip_key": "spanc_scale_list"},
        {"label": "Eval Scale", "key": "eval_base_scale", "default": 2, "tip_key": "spanc_eval_base_scale"},
        {"label": "Implicit Dim", "key": "implicit_dim", "default": 256, "tip_key": "spanc_implicit_dim"},
        {"label": "Latent Layers", "key": "latent_layers", "default": 4, "tip_key": "spanc_latent_layers"},
    ],
    
    # SRFormer
    "srformer": [{"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]"}],
    "srformerv2": [{"label": "Embed Dim", "key": "embed_dim", "default": 240}, {"label": "Depths", "key": "depths", "default": "[4, 4, 4, 4, 4, 4]"}],
    
    # SwinIR & Swin2SR
    "swinir_l": [{"label": "Embed Dim", "key": "embed_dim", "default": 240}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6, 6, 6, 6]"}],
    "swinir_m": [{"label": "Embed Dim", "key": "embed_dim", "default": 180}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6]"}],
    "swinir_s": [{"label": "Embed Dim", "key": "embed_dim", "default": 60}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6]"}],
    
    "swin2sr_l": [{"label": "Embed Dim", "key": "embed_dim", "default": 240}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6, 6, 6, 6, 6, 6]"}],
    "swin2sr_s": [{"label": "Embed Dim", "key": "embed_dim", "default": 60}, {"label": "Depths", "key": "depths", "default": "[6, 6, 6, 6]"}],
    
    # Compact & Others
    "compact": [{"label": "Num Feat", "key": "num_feat", "default": 64}, {"label": "Num Conv", "key": "num_conv", "default": 16}],
    "ultracompact": [{"label": "Num Feat", "key": "num_feat", "default": 64}, {"label": "Num Conv", "key": "num_conv", "default": 8}],
    "superultracompact": [{"label": "Num Feat", "key": "num_feat", "default": 24}, {"label": "Num Conv", "key": "num_conv", "default": 8}],
    "realcugan": [{"label": "Pro", "key": "pro", "default": "false"}, {"label": "Fast", "key": "fast", "default": "false"}],
    "sebica": [{"label": "N", "key": "N", "default": 16}],
    "sebica_mini": [{"label": "N", "key": "N", "default": 8}],
    "seemore_t": [{"label": "Embed Dim", "key": "embedding_dim", "default": 36}, {"label": "Num Experts", "key": "num_experts", "default": 3}],
    "spanplus": [
        {"label": "Feat Channels", "key": "feature_channels", "default": 48},
        {"label": "Upsampler", "key": "upsampler", "default": "dysample", "tip_key": "upsampler",
         "type": "combobox", "choices": ["dysample", "pixelshuffle", "pixelshuffledirect", "nearest+conv"]},
    ],
    "spanplus_s": [
        {"label": "Feat Channels", "key": "feature_channels", "default": 32},
        {"label": "Upsampler", "key": "upsampler", "default": "dysample", "tip_key": "upsampler",
         "type": "combobox", "choices": ["dysample", "pixelshuffle", "pixelshuffledirect", "nearest+conv"]},
    ],
    "tscunet": [{"label": "Dim", "key": "dim", "default": 64}, {"label": "Residual", "key": "residual", "default": "true"}],
    "temporalspan": [{"label": "Feat Channels", "key": "feature_channels", "default": 48}, {"label": "Num Frames", "key": "num_frames", "default": 5}],
    "temporalspanv2": [{"label": "Feat Channels", "key": "feature_channels", "default": 48}, {"label": "Num Frames", "key": "num_frames", "default": 5}],
    # TFDAT (Kim2091) — pas de param frame exposé (fixé en dur à 5 en interne),
    # clip_size UI doit rester à 5 pour cette arch.
    "tfdat": [{"label": "Embed Dim", "key": "embed_dim", "default": 120}, {"label": "Num Groups", "key": "num_groups", "default": 4}, {"label": "Depth/Group", "key": "depth_per_group", "default": 3}, {"label": "Window", "key": "window_size", "default": 8}],
    # FDAT-RD (stinkybread) — presets small/medium/large ; défauts = presets de l'auteur.
    # Recette auteur : scale 2 + unshuffle_mod, patch LQ 120 (multiple de 30 / 60).
    **{_n: [
        {"label": "Unshuffle", "key": "unshuffle_mod", "default": "true", "type": "combobox",
         "choices": ["true", "false"], "tip_key": "fdat_rd_unshuffle"},
        {"label": "Groups", "key": "num_groups", "default": _g, "tip_key": "fdat_rd_groups"},
        {"label": "Depth/Group", "key": "depth_per_group", "default": 2, "tip_key": "fdat_rd_depth"},
        {"label": "Dict Tokens", "key": "num_dict_tokens", "default": _m, "tip_key": "fdat_rd_dict"},
        {"label": "Upsampler", "key": "upsampler_type", "default": "transpose+conv", "type": "combobox",
         "choices": ["transpose+conv", "pixelshuffle", "pixelshuffledirect", "nearest+conv", "dysample"],
         "tip_key": "upsampler"},
        {"label": "Checkpoint", "key": "use_checkpoint", "default": "false", "type": "combobox",
         "choices": ["false", "true"], "tip_key": "fdat_rd_checkpoint"},
    ] for _n, _g, _m in (("fdat_rd_small", 4, 64), ("fdat_rd_medium", 4, 128), ("fdat_rd_large", 6, 256))},
    # FDAT-RD3 defaults follow the author's L1/GAN recipes for stem and resampling.
    **{name: [
        {"label": "Stem", "key": "stem", "default": "resize", "type": "combobox",
         "choices": ["resize", "unshuffle"], "tip_key": "fdat_rd3_stem"},
        {"label": "Resize Kernel", "key": "resize_kernel", "default": "mitchell", "type": "combobox",
         "choices": ["mitchell", "catmull_rom", "spline16", "spline36", "spline64", "lanczos"],
         "tip_key": "fdat_rd3_resize"},
        {"label": "Groups", "key": "num_groups", "default": groups, "tip_key": "fdat_rd3_groups"},
        {"label": "Depth/Group", "key": "depth_per_group", "default": 2, "tip_key": "fdat_rd3_depth"},
        {"label": "Dict Tokens", "key": "num_dict_tokens", "default": tokens, "tip_key": "fdat_rd3_dict"},
        {"label": "Checkpoint", "key": "use_checkpoint", "default": "false", "type": "combobox",
         "choices": ["false", "true"], "tip_key": "fdat_rd3_checkpoint"},
    ] for name, groups, tokens in _FDAT_RD3_PRESETS},
    # TFDAT v2 (Kim2091, branche tfdat-v2 — 2x_bndl_animefilm_v3). clip_size = celui du
    # dataset, injecté par config_handler (la couche de fusion en dépend).
    "tfdatv2": [
        {"label": "Embed Dim", "key": "embed_dim", "default": 120, "tip_key": "embed_dim"},
        {"label": "Num Groups", "key": "num_groups", "default": 4, "tip_key": "n_blocks"},
        {"label": "Depth/Group", "key": "depth_per_group", "default": 3, "tip_key": "tfdatv2_depth"},
        {"label": "Window", "key": "window_size", "default": 8, "tip_key": "window_size"},
        {"label": "Flow Base Ch", "key": "flow_base_ch", "default": 32, "tip_key": "tfdatv2_flow"},
    ],
    
    # Fallback : AUCUN paramètre injecté pour une arch non listée → le factory du moteur
    # utilise ses propres défauts. (Avant : num_feat=64, mais beaucoup d'archs — artcnn,
    # gaterv3_s, realplksr_tiny, rtmosr_ul… — n'acceptent pas `num_feat` → crash
    # "unexpected keyword argument num_feat".)
    "default": []
}

# Taille de patch (lq_size) MINIMUM par arch — les transformers à fenêtre cassent en
# dessous (RuntimeError reshape/shape). Sources : sets REQUIRE_*_HW du moteur (arch_info.py)
# + archs confirmées par le harnais de tests (#6) qui plantaient au patch 64.
# Sert à un AVERTISSEMENT au moment de sauvegarder une config (pas un blocage).
ARCH_MIN_PATCH = {
    # confirmées par le harnais : reshape KO au patch 64 → recommander >= 128 (multiple de 16)
    "atd": 128, "dat": 128, "dat_2": 128, "dat_light": 128, "dat_s": 128,
    "dat_iln": 128, "dat_iln_2": 128, "dat_iln_light": 128, "dat_iln_s": 128,
    "drct": 128, "drct_l": 128, "drct_xl": 128, "dwt": 128, "dwt_s": 128,
    "fdat_xl": 128, "grl_b": 128, "hat_l": 128, "hat_m": 128,
    "hat_iln_l": 128, "hat_iln_l_aligned": 128, "hat_iln_m": 128, "hat_iln_m_aligned": 128,
    "hit_sir": 128, "hit_sng": 128,
    # HEART : fenêtres d'attention de 32 px (+ décalage 16 px, padding reflect) →
    # patch LQ >= 64 ; le template officiel utilise 96 (multiple de 32 conseillé).
    "heart": 64,
    # omnisr: was missing from this table entirely (only drct/drct_l/drct_xl were
    # present). Isolated forward pass only hard-crashes below patch ~16
    # (RuntimeError: Output size is too small at patch=8, both traiNNer-redux and
    # neosr variants), but it's a window-attention arch (window_size=8 default)
    # like its sibling entries above — 128 kept for consistency with those
    # ("confirmées par le harnais") rather than the much lower isolated-forward
    # floor, since real training (GAN discriminator + full loss stack) needs more
    # headroom than a bare forward pass.
    "omnisr": 128,
    # moteur REQUIRE_64_HW
    "cascadedgaze": 64, "hit_lmlt": 64, "lmlt_base": 64, "lmlt_large": 64, "lmlt_tiny": 64,
    "metaflexnet": 64, "scunet_aaf6aa": 64, "tscunet": 64, "temporalspan": 64, "tfdat": 64, "tfdatv2": 64,
    "fdat_rd_small": 60, "fdat_rd_medium": 60, "fdat_rd_large": 60,
    **{name: 60 for name, _, _ in _FDAT_RD3_PRESETS},
    "swin2sr_s": 64, "swin2sr_m": 64, "swin2sr_l": 64, "sst_large": 64,
    # moteur REQUIRE_32_HW
    "emt": 32, "hit_srf": 32, "realcugan": 32, "escrealm": 32, "escrealm_xl": 32,
    "srformerv2": 32, "temporalspanv2": 32,
    "sst_large_plus": 96,
    # DUAL : fenêtres locales 16 + voisinage 32/64 → patch LQ >= 64 (multiple de 16).
    "dual_light": 64, "dual_xs": 64, "dual_s": 64, "dual_m": 64, "dual_l": 64, "dual_xl": 64,
}


# What the pretrained network inside a loss was trained on (badge in the losses panel).
# Checked against the loss code: Percep. Anime = ResNet-50 Danbooru (APISR), LineDistiller
# = anime line-art extractor; VGG-16/19 (Perceptual, FP16, DISTS, Contextual, FDL) and
# InceptionNeXt (SparK) are ImageNet. AESOP uses a user-supplied autoencoder: no badge.
# Losses without an entry use no learned network.
LOSS_NET_BADGE = {
    "loss_percep_anime": "anime",
    "loss_linedistiller": "anime",
    "loss_percep": "photo",
    "loss_percep_fp16": "photo",
    "loss_dists": "photo",
    "loss_contextual": "photo",
    "loss_fdl": "photo",
    "loss_spark": "photo",
}


def arch_min_patch(arch: str) -> int:
    """Taille de patch minimale recommandée pour `arch` (0 = pas de contrainte connue)."""
    return ARCH_MIN_PATCH.get(str(arch), 0)


def fdat_rd_patch_multiple(scale: int, unshuffle_mod: bool) -> int:
    """Input alignment of FDAT-RD (check_img_size): lcm(10, 30) = 30, times the
    pixel-unshuffle factor (4 // scale) when unshuffle_mod is on at scale 1-2.

    An lq_size that is not a multiple of it is always padded in training, so the
    network never learns a real bottom/right border: images whose size is a multiple
    of it then get a dark edge line in tools that run the raw arch (chaiNNer, ONNX)."""
    if unshuffle_mod and scale < 3:
        return 30 * (4 // max(1, scale))
    return 30


# Archs à SCALE FIXE imposé (sinon `assert scale == N` au build → crash).
# cascadedgaze (cgnet) = restauration 1x uniquement (denoise/deblur, pas d'upscale).
# realcugan = exige scale 2/3/4 (refuse 1) — géré séparément côté UI.
ARCH_FIXED_SCALE = {
    "cascadedgaze": 1,
    # MoTSR : _TemporalBase lève ValueError si scale != 2 (design centré 2x).
    "motsr": 2,
    **{name: 2 for name, _, _ in _FDAT_RD3_PRESETS},
}

# Archs avec un SCALE MINIMUM (refusent en dessous → ValueError au build).
# realcugan : scale 2/3/4 uniquement (refuse 1).
ARCH_MIN_SCALE = {
    "realcugan": 2,
}


def arch_fixed_scale(arch: str) -> int:
    """Scale imposé par l'arch (0 = libre). cascadedgaze=1 (restauration only)."""
    return ARCH_FIXED_SCALE.get(str(arch), 0)


def arch_min_scale(arch: str) -> int:
    """Scale minimum imposé par l'arch (0 = pas de contrainte). realcugan=2."""
    return ARCH_MIN_SCALE.get(str(arch), 0)


# Archs avec un ENSEMBLE de scales explicitement supportées (ni min ni max simple).
# msdan (neosr) : forward() ne branche que sur upscale_factor in {2,3,4} — toute
# autre valeur (scale=1 restauration, ou scale=8) laisse `x_up` jamais assigné ->
# UnboundLocalError: cannot access local variable 'x_up' where it is not
# associated with a value. L'arch ne stocke pas non plus le scale dans les poids
# (ambigüité connue), donc il n'y a pas de valeur par défaut sûre à déduire.
ARCH_ALLOWED_SCALES = {
    "msdan": frozenset({2, 3, 4}),
    "lsm_light": frozenset({2, 3, 4}),
    "lsm_s": frozenset({2, 3, 4}),
    "lsm": frozenset({2, 3, 4}),
    # swin2sr_l uses the "nearest+conv" upsampler, which asserts upscale == 4.
    "swin2sr_l": frozenset({4}),
    # WSR / DUAL (Rift73) : 1x, 2x et 4x natifs uniquement (ValueError sinon).
    "wsr_mobile": frozenset({1, 2, 4}),
    "wsr_superultracompact": frozenset({1, 2, 4}),
    "wsr_ultracompact": frozenset({1, 2, 4}),
    "wsr_compact": frozenset({1, 2, 4}),
    "wsr": frozenset({1, 2, 4}),
    "dual_light": frozenset({1, 2, 4}),
    "dual_xs": frozenset({1, 2, 4}),
    "dual_s": frozenset({1, 2, 4}),
    "dual_m": frozenset({1, 2, 4}),
    "dual_l": frozenset({1, 2, 4}),
    "dual_xl": frozenset({1, 2, 4}),
}


# Engine-specific limits. NeoSR esrgan: x1/x2 through pixel-unshuffle, then two fixed
# x2 upconvs = x4 only — x3/x8 crash at the first iteration (size mismatch 256 vs 512).
NEOSR_ALLOWED_SCALES = {
    "esrgan": frozenset({1, 2, 4}),
}


def arch_allowed_scales(arch: str, engine: str = "") -> frozenset:
    """Ensemble exact des scales supportées par `arch` (vide = pas de contrainte connue)."""
    if "neosr" in str(engine).lower() and str(arch) in NEOSR_ALLOWED_SCALES:
        return NEOSR_ALLOWED_SCALES[str(arch)]
    return ARCH_ALLOWED_SCALES.get(str(arch), frozenset())

# Estimations VRAM pour Redux — mis à jour avec bench 2026-05-19 (GTX 1080 Ti, scale=1, SMI normalisé)
# Facteurs relatifs à compact (2.09 GB SMI @ patch=96 → référence = 1.0)
REDUX_VRAM_FACTORS = {
    # Compact family — très léger
    "superultracompact": 0.75, "ultracompact": 0.86, "compact": 1.0,
    # SPAN family
    "span": 1.23, "span_s": 1.20, "spanplus": 1.10, "spanplus_s": 0.91,
    # RTMoSR / MoSR
    "rtmosr_l": 0.74, "rtmosr": 1.11, "rtmosr_ul": 0.60, "mosrv2": 0.77, "mosr_t": 0.95, "mosr": 1.5,
    # ArtCNN
    "artcnn_r16f96": 1.01, "artcnn_r8f64": 0.80, "artcnn_r8f48": 0.70, "artcnn_r3f24": 0.55,
    # PLKSR / RealPLKSR
    "plksr": 1.22, "plksr_tiny": 1.04, "realplksr": 1.38, "realplksr_tiny": 1.18, "realplksr_large": 2.5,
    # ESRGAN
    "esrgan": 0.88, "esrgan_lite": 0.78,
    # SwinIR — mesure scale=1 beaucoup plus légère que scale=4
    "swinir_s": 0.84, "swinir_m": 3.0, "swinir_l": 5.0,
    "swin2sr_s": 1.0, "swin2sr_m": 3.0, "swin2sr_l": 5.0,
    # HAT family
    "hat_s": 4.0, "hat_m": 5.0, "hat_l": 6.0,
    # HAT i-LN family (arXiv 2504.06629) — même coût que HAT non-iLN
    "hat_iln_s": 4.0, "hat_iln_m": 5.0, "hat_iln_l": 6.0, "hat_iln_l_aligned": 6.0, "hat_iln_m_aligned": 5.0,
    # DAT family
    "dat": 4.0, "dat_s": 3.5, "dat_2": 4.5, "dat_light": 2.0,
    # DAT i-LN family (arXiv 2504.06629) — même coût que DAT non-iLN
    "dat_iln": 4.0, "dat_iln_s": 3.5, "dat_iln_2": 4.5, "dat_iln_light": 2.0,
    # DocRes (Restormer-style, attention canal — moins gourmand que l'attention
    # spatiale/fenêtrée de HAT/DAT à dim équivalente) — estimation non benchmarkée
    "docres_base": 1.8, "docres_large": 3.2,
    # DRCT family
    "drct": 1.59, "drct_l": 4.0, "drct_xl": 5.0, "drct_s": 2.5,
    # Omni / Attention — VRAM élevée (5.33 GB SMI)
    "omnisr": 2.55,
    # ELan
    "elan_light": 1.95, "elan": 3.0,
    # Heavy / experimental
    "man": 5.07, "man_light": 1.60, "man_tiny": 1.00,
    "safmn": 1.02, "safmn_l": 2.62,
    "seemore_t": 1.40, "lkfmixer_t": 1.19, "lkfmixer_b": 2.5, "lkfmixer_l": 4.0,
    "lmlt_tiny": 1.06, "lmlt_base": 2.0, "lmlt_large": 3.5,
    "gaterv3_s": 1.35, "gaterv3": 2.5,
    "smosr": 0.65,
    "spanf": 0.55, "spanpp": 0.72,
    "gfisrv2": 0.70,
    "figsr": 0.70,
    # ParagonSR v1 (Phhofm) — conv-first, Magic Kernel upsampler
    "paragonsr_nano": 0.35, "paragonsr_tiny": 0.50, "paragonsr_xs": 0.65,
    "paragonsr_s": 0.80, "paragonsr_m": 1.10, "paragonsr_l": 1.50, "paragonsr_xl": 2.00,
    "paragonsr_anime": 0.85,
    # ParagonSR2 (Phhofm) — dual-path, selective attention, deployment-first
    "paragonsr2_realtime": 0.30, "paragonsr2_stream": 0.50, "paragonsr2_photo": 0.80,
    "paragonsr2_pro": 1.20, "paragonsr2_ultimate": 2.50, "paragonsr2_ultimate_v2": 2.50,
    # WSR / DUAL (Rift73) — provisoire, à mesurer
    "wsr_mobile": 0.40, "wsr_superultracompact": 0.55, "wsr_ultracompact": 0.80,
    "wsr_compact": 0.95, "wsr": 1.30,
    "dual_light": 2.20, "dual_xs": 3.00, "dual_s": 3.80, "dual_m": 4.60, "dual_l": 6.00, "dual_xl": 7.50,
    "sebica": 0.75, "sebica_mini": 0.60,
    "ditn_real": 1.98, "ditn": 3.0,
    "eimn_a": 0.94, "eimn_l": 2.0,
    "realcugan": 0.80, "scunet_aaf6aa": 1.1,
    # GRL / FDAT / Heavy
    "fdat": 1.3, "fdat_xl": 1.7, "grl_b": 1.6, "grl_s": 1.3,
    "rgt": 1.6, "srformer": 1.3, "atd": 1.5, "atd_light": 1.0,
    "default": 1.2,
}

# ── Tooltips added 2026-10-29: fields that had none (audit of the Config tab), with the
# criterion values each engine really accepts (checked against the engine sources). ──
_CRIT_FR = ("\n\nCritère (comparaison des features / pixels) :\n"
            "• l1 : écart absolu, net, garde les bords.\n"
            "• l2 : écart au carré, plus doux, pénalise fort les grosses erreurs (peut lisser).\n"
            "• charbonnier : comme l1 mais dérivable en 0, plus stable.\n"
            "• huber : l2 pour les petits écarts, l1 pour les grands.")
_CRIT_EN = ("\n\nCriterion (how features / pixels are compared):\n"
            "• l1: absolute difference, sharp, keeps edges.\n"
            "• l2: squared difference, softer, punishes big errors hard (can smooth).\n"
            "• charbonnier: like l1 but smooth at 0, more stable.\n"
            "• huber: l2 for small differences, l1 for large ones.")
TOOLTIPS.update({
    "percep_criterion": "Critère de VGG Perceptual.\n• TraiNNer-Redux : charbonnier (défaut), l1, fd, pd, fd+l1, pd+l1.\n  - fd (feature distribution) : compare la distribution des features (projections aléatoires) plutôt que pixel à pixel → textures plus naturelles, un peu plus lent.\n  - pd : variante sur les features ReLU.\n  - fd+l1 / pd+l1 : distribution + l1, le plus complet.\n• NeoSR : huber (défaut), l1, l2, charbonnier, chc_loss (Clipped Huber + similarité cosinus).\nAvant : l2 / huber étaient proposés en Redux et devenaient l1 sans le dire.",
    "percep_fp16_criterion": "Critère de Perceptual FP16 (VGG en demi-précision) : charbonnier (défaut), l1, fd, pd, fd+l1, pd+l1 (voir VGG Perceptual).",
    "percep_anime_criterion": "Critère de Perceptual Anime : l1 (défaut) ou charbonnier." + _CRIT_FR,
    "linedistiller_criterion": "Critère de LineDistiller (compare les cartes de traits extraites de la sortie et de la GT) : l1 (défaut, traits nets) ou charbonnier." + _CRIT_FR,
    "ldl_criterion": "Critère de LDL (pondération des artefacts) : TraiNNer-Redux l1, l2, charbonnier, huber ; NeoSR l1, l2, huber, chc." + _CRIT_FR,
    "color_criterion": "Critère de Color Loss (canaux de chrominance UV après réduction) : l1 (défaut), l2, charbonnier." + _CRIT_FR,
    "luma_criterion": "Critère de Luma Loss (canal de luminance seul) : l1 (défaut), l2, charbonnier." + _CRIT_FR,
    "gv_criterion": "Critère de Gradient Variance : charbonnier (défaut), l1, l2." + _CRIT_FR,
    "aesop_criterion": "Critère d'AESOP (compare les sorties de l'autoencodeur fourni) : charbonnier (défaut) ou l1.",
    "spark_criterion": "Critère de SparK :\n• fd (défaut) : distance entre distributions de features (InceptionNeXt), textures naturelles.\n• charbonnier : écart point à point des features, plus strict.",
    "spark_path": "SparK — chemin vers les poids InceptionNeXt pré-entraînés.\nVide = poids téléchargés automatiquement par le moteur.",
    "gv_patch_size": "Gradient Variance — taille des blocs où la variance du gradient est comparée.\n[+] Plus grand : structures plus larges.\n[-] Plus petit : détails fins.\nDéfaut : 16 (blocs sans recouvrement ; le bord qui ne tient pas dans un bloc est ignoré).",
    "ldl_ksize": "LDL (NeoSR) — taille de la fenêtre locale qui mesure la variance du résidu.\nDéfaut : 7.",
    "ff_alpha": "Focal Frequency — exposant du poids spectral.\n[+] Plus haut : insiste sur les fréquences mal reconstruites (souvent les hautes).\nDéfaut : 1.0.",
    "cosim_lambda": "CosimLoss — multiplicateur de la distance cosinus (1 − similarité des couleurs par pixel).\nDéfaut : 5.",
    "ctx_distance_type": "Contextual Loss — distance entre features : cosine (défaut), l1, l2.\ncosine : compare l'orientation des features (style/texture), indépendant de leur intensité.",
    "ctx_band_width": "Contextual Loss — largeur de bande h (douceur de l'appariement des features).\n[+] Plus grand : appariement plus tolérant.\n[-] Plus petit : plus strict.\nDéfaut : 0.5 (doit être > 0).",
    "hsluv_hue_weight": "HSLuv Loss — poids de l'écart de teinte. Défaut : 0.33.",
    "hsluv_sat_weight": "HSLuv Loss — poids de l'écart de saturation. Défaut : 0.33.",
    "hsluv_lum_weight": "HSLuv Loss — poids de l'écart de luminosité. Défaut : 0.33.",
    "bcedice_weight_bce": "BCE + Dice — poids de la partie BCE (erreur par pixel). Défaut : 1.0.",
    "bcedice_weight_dice": "BCE + Dice — poids de la partie Dice (recouvrement global, utile pour les masques / traits fins). Défaut : 1.0.",
    "consistency_blur": "Consistency Loss (NeoSR) — flou gaussien (21 px, sigma 3) avant la comparaison : ne regarde que les couleurs moyennes, pas le détail.",
    "consistency_cosim": "Consistency Loss (NeoSR) — ajoute une similarité cosinus sur la chrominance Oklab.",
    "consistency_saturation": "Consistency Loss (NeoSR) — poids de l'écart de saturation (chroma Oklab). Défaut : 1.0.",
    "consistency_brightness": "Consistency Loss (NeoSR) — poids de l'écart de luminosité (CIE L*). Défaut : 1.0.",
    "mssim_window_size": "MS-SSIM (NeoSR) — taille de la fenêtre gaussienne. Défaut : 11.",
    "mssim_sigma": "MS-SSIM (NeoSR) — écart-type de la fenêtre gaussienne. Défaut : 1.5.",
    "mssim_k1": "MS-SSIM (NeoSR) — constante de stabilité de la luminance. Défaut : 0.01.",
    "mssim_k2": "MS-SSIM (NeoSR) — constante de stabilité du contraste. Défaut : 0.03.",
    "loss_edge": "Edge Loss — TraiNNer-Redux uniquement : SobelEdgeLoss (gradients Sobel X+Y sur la luma, MSE sur leur amplitude).\n[+] Contours plus marqués.\n[-] La MSE écrase les traits pâles ; LineDistiller est souvent meilleur pour l'anime.\nNeoSR n'a pas de loss Edge (l'ancienne option n'était pas lue par le moteur).",
    "dyn_gan_weight": "Poids de la loss GAN (adversaire) dans la perte totale du générateur.\n[+] Plus haut : plus de texture et de netteté inventées, risque d'artefacts.\n[-] Plus bas : plus fidèle, plus lisse.\nTypique : 0.05-0.15 (lsgan). Surveiller d_fake dans le log.",
    "gan_weight_d2": "Poids de la loss GAN du 2e discriminateur (s'ajoute à celle du 1er).\nGarder plus bas que le 1er (ex. moitié).",
    "net_d2_type": "Type du 2e discriminateur. Il juge les mêmes images que le 1er : choisir un type complémentaire (ex. UNet + PatchGAN), pas le même.",
    "arch": "Architecture du générateur (le réseau entraîné).\nLes paramètres propres à l'archi apparaissent en dessous ; l'estimation VRAM / vitesse suit l'archi.",
    "channels_last": "Format mémoire channels_last.\n[+] Plus rapide sur les GPU à Tensor Cores (RTX) avec AMP.\n[-] Sans effet ou plus lent sur Pascal (GTX 10xx). Désactivé d'office pour les archis vidéo.",
    "num_worker_per_gpu": "Nombre de processus qui chargent les images en parallèle.\n[+] Plus : GPU mieux alimenté (surtout en OTF).\n[-] Plus de RAM et de CPU. Typique : 4-8.",
    "print_freq": "Fréquence des lignes de log (itérations).\nDéfaut : 100.",
    "tile_val": "Validation — taille des tuiles (en pixels LQ) pour traiter les grandes images sans saturer la VRAM.\n0 = image entière.",
    "tile_pad": "Validation — marge recouverte entre tuiles (pixels), pour éviter les joints visibles.",
    "aug_debug_limit": "Nombre maximal de batchs d'augmentation (MoA) enregistrés en images quand le debug est actif.",
    "high_order_degradations_debug_limit": "Nombre maximal d'images LQ OTF enregistrées quand le debug OTF est actif (0 = sans limite).",
    "n_block": "Nombre de blocs de traitement.",
    "filters": "Nombre de canaux internes (filtres).\n[+] Plus : modèle plus capable, plus lent.\n[-] Moins : modèle léger, rapide.",
})
TOOLTIPS_EN.update({
    "percep_criterion": "VGG Perceptual criterion.\n• TraiNNer-Redux: charbonnier (default), l1, fd, pd, fd+l1, pd+l1.\n  - fd (feature distribution): compares the distribution of the features (random projections) instead of pixel by pixel → more natural textures, a bit slower.\n  - pd: variant on the ReLU features.\n  - fd+l1 / pd+l1: distribution + l1, the most complete.\n• NeoSR: huber (default), l1, l2, charbonnier, chc_loss (Clipped Huber + cosine similarity).\nBefore: l2 / huber were offered on Redux and silently became l1.",
    "percep_fp16_criterion": "Perceptual FP16 (half-precision VGG) criterion: charbonnier (default), l1, fd, pd, fd+l1, pd+l1 (see VGG Perceptual).",
    "percep_anime_criterion": "Perceptual Anime criterion: l1 (default) or charbonnier." + _CRIT_EN,
    "linedistiller_criterion": "LineDistiller criterion (compares the line maps extracted from the output and the GT): l1 (default, sharp lines) or charbonnier." + _CRIT_EN,
    "ldl_criterion": "LDL (artifact weighting) criterion: TraiNNer-Redux l1, l2, charbonnier, huber; NeoSR l1, l2, huber, chc." + _CRIT_EN,
    "color_criterion": "Color Loss criterion (UV chroma channels after downscaling): l1 (default), l2, charbonnier." + _CRIT_EN,
    "luma_criterion": "Luma Loss criterion (luminance channel only): l1 (default), l2, charbonnier." + _CRIT_EN,
    "gv_criterion": "Gradient Variance criterion: charbonnier (default), l1, l2." + _CRIT_EN,
    "aesop_criterion": "AESOP criterion (compares the outputs of the given autoencoder): charbonnier (default) or l1.",
    "spark_criterion": "SparK criterion:\n• fd (default): distance between feature distributions (InceptionNeXt), natural textures.\n• charbonnier: point-to-point feature difference, stricter.",
    "spark_path": "SparK — path to the pretrained InceptionNeXt weights.\nEmpty = weights downloaded by the engine.",
    "gv_patch_size": "Gradient Variance — size of the blocks where the gradient variance is compared.\n[+] Larger: broader structures.\n[-] Smaller: fine details.\nDefault: 16 (non-overlapping blocks; a border that does not fill a block is ignored).",
    "ldl_ksize": "LDL (NeoSR) — size of the local window that measures the residual variance.\nDefault: 7.",
    "ff_alpha": "Focal Frequency — exponent of the spectral weight.\n[+] Higher: focuses on the badly rebuilt frequencies (often the high ones).\nDefault: 1.0.",
    "cosim_lambda": "CosimLoss — multiplier of the cosine distance (1 − per-pixel colour similarity).\nDefault: 5.",
    "ctx_distance_type": "Contextual Loss — feature distance: cosine (default), l1, l2.\ncosine: compares the orientation of the features (style/texture), whatever their intensity.",
    "ctx_band_width": "Contextual Loss — band width h (softness of the feature matching).\n[+] Larger: more tolerant matching.\n[-] Smaller: stricter.\nDefault: 0.5 (must be > 0).",
    "hsluv_hue_weight": "HSLuv Loss — weight of the hue difference. Default: 0.33.",
    "hsluv_sat_weight": "HSLuv Loss — weight of the saturation difference. Default: 0.33.",
    "hsluv_lum_weight": "HSLuv Loss — weight of the lightness difference. Default: 0.33.",
    "bcedice_weight_bce": "BCE + Dice — weight of the BCE part (per-pixel error). Default: 1.0.",
    "bcedice_weight_dice": "BCE + Dice — weight of the Dice part (overall overlap, useful for masks / thin lines). Default: 1.0.",
    "consistency_blur": "Consistency Loss (NeoSR) — Gaussian blur (21 px, sigma 3) before comparing: only the average colours count, not the detail.",
    "consistency_cosim": "Consistency Loss (NeoSR) — adds a cosine similarity on the Oklab chroma.",
    "consistency_saturation": "Consistency Loss (NeoSR) — weight of the saturation difference (Oklab chroma). Default: 1.0.",
    "consistency_brightness": "Consistency Loss (NeoSR) — weight of the lightness difference (CIE L*). Default: 1.0.",
    "mssim_window_size": "MS-SSIM (NeoSR) — size of the Gaussian window. Default: 11.",
    "mssim_sigma": "MS-SSIM (NeoSR) — standard deviation of the Gaussian window. Default: 1.5.",
    "mssim_k1": "MS-SSIM (NeoSR) — luminance stability constant. Default: 0.01.",
    "mssim_k2": "MS-SSIM (NeoSR) — contrast stability constant. Default: 0.03.",
    "loss_edge": "Edge Loss — TraiNNer-Redux only: SobelEdgeLoss (Sobel X+Y gradients on luma, MSE on their magnitude).\n[+] Stronger contours.\n[-] The MSE crushes faint lines; LineDistiller is often better for anime.\nNeoSR has no Edge loss (the old option was never read by the engine).",
    "dyn_gan_weight": "Weight of the GAN (adversarial) loss in the generator's total loss.\n[+] Higher: more invented texture and sharpness, risk of artifacts.\n[-] Lower: more faithful, smoother.\nTypical: 0.05-0.15 (lsgan). Watch d_fake in the log.",
    "gan_weight_d2": "Weight of the 2nd discriminator's GAN loss (added to the 1st one).\nKeep it below the 1st (e.g. half).",
    "net_d2_type": "Type of the 2nd discriminator. It judges the same images as the 1st: pick a complementary type (e.g. UNet + PatchGAN), not the same.",
    "arch": "Generator architecture (the network being trained).\nIts own parameters appear below; the VRAM / speed estimate follows the architecture.",
    "channels_last": "channels_last memory format.\n[+] Faster on Tensor Core GPUs (RTX) with AMP.\n[-] No gain or slower on Pascal (GTX 10xx). Always off for video architectures.",
    "num_worker_per_gpu": "Number of processes loading images in parallel.\n[+] More: GPU better fed (especially with OTF).\n[-] More RAM and CPU. Typical: 4-8.",
    "print_freq": "Log line frequency (iterations).\nDefault: 100.",
    "tile_val": "Validation — tile size (LQ pixels) to process large images without filling the VRAM.\n0 = whole image.",
    "tile_pad": "Validation — overlap between tiles (pixels), to avoid visible seams.",
    "aug_debug_limit": "Maximum number of augmentation (MoA) batches saved as images when debug is on.",
    "high_order_degradations_debug_limit": "Maximum number of OTF LQ images saved when OTF debug is on (0 = no limit).",
    "n_block": "Number of processing blocks.",
    "filters": "Number of internal channels (filters).\n[+] More: more capable model, slower.\n[-] Fewer: light, fast model.",
})
