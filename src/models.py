"""Esnek spektral analiz uygulaması için üç seviyeli metaveri ve analiz profili modelleri."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


def _coerce_str(value: Any, default: str = "") -> str:
    """Değeri güvenli şekilde metne dönüştürür."""
    if value is None:
        return default
    return str(value)


def _coerce_bool(value: Any, default: bool = False) -> bool:
    """Değeri güvenli şekilde mantıksal türe dönüştürür."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "evet", "yes", "on", "dogru", "doğru"}:
        return True
    if text in {"0", "false", "hayir", "hayır", "no", "off", "yanlis", "yanlış", ""}:
        return False
    return default


def _coerce_float(value: Any, default: float) -> float:
    """Değeri güvenli şekilde ondalıklı sayıya dönüştürür."""
    if value is None or value == "":
        return default
    return float(value)


def _coerce_optional_float(value: Any) -> float | None:
    """Değeri opsiyonel ondalıklı sayıya dönüştürür."""
    if value is None or value == "":
        return None
    return float(value)


def _coerce_int(value: Any, default: int) -> int:
    """Değeri güvenli şekilde tam sayıya dönüştürür."""
    if value is None or value == "":
        return default
    return int(value)


def _coerce_str_list(value: Any, default: list[str] | None = None) -> list[str]:
    """Değeri metin listesine dönüştürür."""
    if value is None:
        return list(default) if default is not None else []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item) for item in value if item is not None and str(item) != ""]


@dataclass
class CihazProfili:
    """1. Seviye Metaveri: Spektroradyometre cihaz ve optik prob profili."""

    profil_id: str = "asd_fieldspec_4"
    marka: str = "ASD"
    model: str = "FieldSpec 4"
    seri_no: str = ""
    optik_prob: str = "Fiber / Tabanca Prob"
    dedektor_gecisleri_nm: list[float] = field(default_factory=lambda: [1000.0, 1800.0])
    dalga_boyu_birimi: str = "nm"
    yansitim_olcegi: str = "oran"
    onerilen_isinma_dk: int = 15
    radyans_isinma_dk: int = 60
    kullanim_uyarisi: str = (
        "Cihaz yeniden açıldığında önerilen ısınma süresi beklenmeli, "
        "ölçüm ayarları optimize edilmeli ve yeni beyaz referans alınmalıdır. "
        "Işık koşulları değişirse beyaz referans yenilenmelidir."
    )

    def to_dict(self) -> dict[str, Any]:
        """Modeli JSON uyumlu sözlüğe dönüştürür."""
        return {
            "profil_id": str(self.profil_id),
            "marka": str(self.marka),
            "model": str(self.model),
            "seri_no": str(self.seri_no),
            "optik_prob": str(self.optik_prob),
            "dedektor_gecisleri_nm": [float(x) for x in self.dedektor_gecisleri_nm],
            "dalga_boyu_birimi": str(self.dalga_boyu_birimi),
            "yansitim_olcegi": str(self.yansitim_olcegi),
            "onerilen_isinma_dk": int(self.onerilen_isinma_dk),
            "radyans_isinma_dk": int(self.radyans_isinma_dk),
            "kullanim_uyarisi": str(self.kullanim_uyarisi),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CihazProfili:
        """Sözlükten `CihazProfili` örneği oluşturur."""
        defaults = cls()
        raw_transitions = data.get("dedektor_gecisleri_nm")
        if raw_transitions is None:
            transitions = list(defaults.dedektor_gecisleri_nm)
        else:
            transitions = [float(x) for x in raw_transitions]

        return cls(
            profil_id=_coerce_str(data.get("profil_id"), defaults.profil_id),
            marka=_coerce_str(data.get("marka"), defaults.marka),
            model=_coerce_str(data.get("model"), defaults.model),
            seri_no=_coerce_str(data.get("seri_no"), defaults.seri_no),
            optik_prob=_coerce_str(data.get("optik_prob"), defaults.optik_prob),
            dedektor_gecisleri_nm=transitions,
            dalga_boyu_birimi=_coerce_str(
                data.get("dalga_boyu_birimi"), defaults.dalga_boyu_birimi
            ),
            yansitim_olcegi=_coerce_str(data.get("yansitim_olcegi"), defaults.yansitim_olcegi),
            onerilen_isinma_dk=_coerce_int(
                data.get("onerilen_isinma_dk"), defaults.onerilen_isinma_dk
            ),
            radyans_isinma_dk=_coerce_int(
                data.get("radyans_isinma_dk"), defaults.radyans_isinma_dk
            ),
            kullanim_uyarisi=_coerce_str(
                data.get("kullanim_uyarisi"), defaults.kullanim_uyarisi
            ),
        )


@dataclass
class OlcumOturumu:
    """2. Seviye Metaveri: Ölçüm oturumu, ısınma ve beyaz referans kaydı."""

    oturum_id: str = "oturum_1"
    tarih: str = ""
    acilis_saati: str = ""
    beyaz_referans_saatleri: list[str] = field(default_factory=list)
    beyaz_referans_idleri: list[str] = field(default_factory=list)
    cihaz_sicakligi_c: float | None = None
    isik_kosullari_notu: str = ""
    kontrol_paneli_var_mi: bool = False
    kontrol_panelleri: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Modeli JSON uyumlu sözlüğe dönüştürür."""
        return {
            "oturum_id": str(self.oturum_id),
            "tarih": str(self.tarih),
            "acilis_saati": str(self.acilis_saati),
            "beyaz_referans_saatleri": [str(x) for x in self.beyaz_referans_saatleri],
            "beyaz_referans_idleri": [str(x) for x in self.beyaz_referans_idleri],
            "cihaz_sicakligi_c": (
                None if self.cihaz_sicakligi_c is None else float(self.cihaz_sicakligi_c)
            ),
            "isik_kosullari_notu": str(self.isik_kosullari_notu),
            "kontrol_paneli_var_mi": bool(self.kontrol_paneli_var_mi),
            "kontrol_panelleri": [dict(panel) for panel in self.kontrol_panelleri],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OlcumOturumu:
        """Sözlükten `OlcumOturumu` örneği oluşturur."""
        defaults = cls()
        raw_panels = data.get("kontrol_panelleri")
        panels = [dict(p) for p in raw_panels if isinstance(p, Mapping)] if raw_panels else []

        return cls(
            oturum_id=_coerce_str(data.get("oturum_id"), defaults.oturum_id),
            tarih=_coerce_str(data.get("tarih"), defaults.tarih),
            acilis_saati=_coerce_str(data.get("acilis_saati"), defaults.acilis_saati),
            beyaz_referans_saatleri=_coerce_str_list(data.get("beyaz_referans_saatleri")),
            beyaz_referans_idleri=_coerce_str_list(data.get("beyaz_referans_idleri")),
            cihaz_sicakligi_c=_coerce_optional_float(data.get("cihaz_sicakligi_c")),
            isik_kosullari_notu=_coerce_str(
                data.get("isik_kosullari_notu"), defaults.isik_kosullari_notu
            ),
            kontrol_paneli_var_mi=_coerce_bool(
                data.get("kontrol_paneli_var_mi"), defaults.kontrol_paneli_var_mi
            ),
            kontrol_panelleri=panels,
        )


@dataclass
class SpektrumKaydi:
    """3. Seviye Metaveri: Sütun adından bağımsız tekil spektrum kimlik ve bağlam kaydı."""

    spektrum_id: str
    kaynak_sutun: str
    etiket: str
    oturum_id: str = ""
    referans_id: str = ""
    olcum_saati: str = ""
    tur_cesit: str = ""
    lokasyon_bahce_parsel: str = ""
    agac_id: str = ""
    tekrar_no: str = ""
    fenolojik_donem: str = ""
    olcum_hedefi: str = "agac_taci"
    onceki_duzeltme_durumu: str = "ham"
    inceleme_adayi: bool = False
    inceleme_nedeni: str = ""
    referans_ortalamaya_dahil: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Modeli JSON uyumlu sözlüğe dönüştürür."""
        return {
            "spektrum_id": str(self.spektrum_id),
            "kaynak_sutun": str(self.kaynak_sutun),
            "etiket": str(self.etiket),
            "oturum_id": str(self.oturum_id),
            "referans_id": str(self.referans_id),
            "olcum_saati": str(self.olcum_saati),
            "tur_cesit": str(self.tur_cesit),
            "lokasyon_bahce_parsel": str(self.lokasyon_bahce_parsel),
            "agac_id": str(self.agac_id),
            "tekrar_no": str(self.tekrar_no),
            "fenolojik_donem": str(self.fenolojik_donem),
            "olcum_hedefi": str(self.olcum_hedefi),
            "onceki_duzeltme_durumu": str(self.onceki_duzeltme_durumu),
            "inceleme_adayi": bool(self.inceleme_adayi),
            "inceleme_nedeni": str(self.inceleme_nedeni),
            "referans_ortalamaya_dahil": bool(self.referans_ortalamaya_dahil),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SpektrumKaydi:
        """Sözlükten `SpektrumKaydi` örneği oluşturur."""
        kaynak_sutun = _coerce_str(data.get("kaynak_sutun"), "")
        spektrum_id = _coerce_str(data.get("spektrum_id"), kaynak_sutun)
        if not kaynak_sutun:
            kaynak_sutun = spektrum_id
        etiket = _coerce_str(data.get("etiket"), spektrum_id or kaynak_sutun)

        return cls(
            spektrum_id=spektrum_id,
            kaynak_sutun=kaynak_sutun,
            etiket=etiket,
            oturum_id=_coerce_str(data.get("oturum_id"), ""),
            referans_id=_coerce_str(data.get("referans_id"), ""),
            olcum_saati=_coerce_str(data.get("olcum_saati"), ""),
            tur_cesit=_coerce_str(data.get("tur_cesit"), ""),
            lokasyon_bahce_parsel=_coerce_str(data.get("lokasyon_bahce_parsel"), ""),
            agac_id=_coerce_str(data.get("agac_id"), ""),
            tekrar_no=_coerce_str(data.get("tekrar_no"), ""),
            fenolojik_donem=_coerce_str(data.get("fenolojik_donem"), ""),
            olcum_hedefi=_coerce_str(data.get("olcum_hedefi"), "agac_taci"),
            onceki_duzeltme_durumu=_coerce_str(data.get("onceki_duzeltme_durumu"), "ham"),
            inceleme_adayi=_coerce_bool(data.get("inceleme_adayi"), False),
            inceleme_nedeni=_coerce_str(data.get("inceleme_nedeni"), ""),
            referans_ortalamaya_dahil=_coerce_bool(
                data.get("referans_ortalamaya_dahil"), True
            ),
        )


@dataclass
class AnalizProfili:
    """Kaydedilebilir esnek spektral analiz yapılandırma profili."""

    profil_adi: str = "Genel Spektral Kütüphane"
    aciklama: str = ""
    cihaz_profili: CihazProfili = field(default_factory=CihazProfili)
    dalga_boyu_birimi: str = "nm"
    yansitim_olcegi: str = "oran"
    dislanan_araliklar_nm: list[tuple[float, float]] = field(default_factory=list)
    splice_modu: str = "none"
    splice_esigi: float = 0.002
    junction_nm: float = 1000.0
    uygulama_sirasi: str = "tekil"
    apply_savgol: bool = False
    savgol_window: int = 11
    savgol_polyorder: int = 2
    secili_metrikler: list[str] = field(default_factory=lambda: ["SAM"])
    bolge_modu: str = "iki_bolgeli"
    karsilastirma_modu: str = "all_pairs"
    grup_anahtarlari: list[str] = field(default_factory=list)
    karsilastirma_alanlari: list[str] = field(default_factory=list)
    kosul_alani: str = ""
    kosul_degerleri: list[str] = field(default_factory=list)
    zeytin_sutun_ayristir: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Analiz profilini JSON uyumlu sözlüğe dönüştürür."""
        return {
            "profil_adi": str(self.profil_adi),
            "aciklama": str(self.aciklama),
            "cihaz_profili": self.cihaz_profili.to_dict(),
            "dalga_boyu_birimi": str(self.dalga_boyu_birimi),
            "yansitim_olcegi": str(self.yansitim_olcegi),
            "dislanan_araliklar_nm": [
                [float(start), float(end)] for start, end in self.dislanan_araliklar_nm
            ],
            "splice_modu": str(self.splice_modu),
            "splice_esigi": float(self.splice_esigi),
            "junction_nm": float(self.junction_nm),
            "uygulama_sirasi": str(self.uygulama_sirasi),
            "apply_savgol": bool(self.apply_savgol),
            "savgol_window": int(self.savgol_window),
            "savgol_polyorder": int(self.savgol_polyorder),
            "secili_metrikler": [str(m) for m in self.secili_metrikler],
            "bolge_modu": str(self.bolge_modu),
            "karsilastirma_modu": str(self.karsilastirma_modu),
            "grup_anahtarlari": [str(k) for k in self.grup_anahtarlari],
            "karsilastirma_alanlari": [str(k) for k in self.karsilastirma_alanlari],
            "kosul_alani": str(self.kosul_alani),
            "kosul_degerleri": [str(v) for v in self.kosul_degerleri],
            "zeytin_sutun_ayristir": bool(self.zeytin_sutun_ayristir),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnalizProfili:
        """Sözlükten `AnalizProfili` örneği oluşturur."""
        defaults = cls()
        raw_device = data.get("cihaz_profili")
        if isinstance(raw_device, CihazProfili):
            device = raw_device
        elif isinstance(raw_device, Mapping):
            device = CihazProfili.from_dict(raw_device)
        else:
            device = CihazProfili()

        raw_ranges = data.get("dislanan_araliklar_nm")
        excluded_ranges: list[tuple[float, float]] = []
        if raw_ranges:
            for item in raw_ranges:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    start, end = float(item[0]), float(item[1])
                    excluded_ranges.append((min(start, end), max(start, end)))

        raw_metrics = data.get("secili_metrikler")
        metrics = (
            _coerce_str_list(raw_metrics)
            if raw_metrics is not None
            else list(defaults.secili_metrikler)
        )
        if not metrics:
            metrics = list(defaults.secili_metrikler)

        return cls(
            profil_adi=_coerce_str(data.get("profil_adi"), defaults.profil_adi),
            aciklama=_coerce_str(data.get("aciklama"), defaults.aciklama),
            cihaz_profili=device,
            dalga_boyu_birimi=_coerce_str(
                data.get("dalga_boyu_birimi"), defaults.dalga_boyu_birimi
            ),
            yansitim_olcegi=_coerce_str(data.get("yansitim_olcegi"), defaults.yansitim_olcegi),
            dislanan_araliklar_nm=excluded_ranges,
            splice_modu=_coerce_str(data.get("splice_modu"), defaults.splice_modu),
            splice_esigi=_coerce_float(data.get("splice_esigi"), defaults.splice_esigi),
            junction_nm=_coerce_float(data.get("junction_nm"), defaults.junction_nm),
            uygulama_sirasi=_coerce_str(data.get("uygulama_sirasi"), defaults.uygulama_sirasi),
            apply_savgol=_coerce_bool(data.get("apply_savgol"), defaults.apply_savgol),
            savgol_window=_coerce_int(data.get("savgol_window"), defaults.savgol_window),
            savgol_polyorder=_coerce_int(
                data.get("savgol_polyorder"), defaults.savgol_polyorder
            ),
            secili_metrikler=metrics,
            bolge_modu=_coerce_str(data.get("bolge_modu"), defaults.bolge_modu),
            karsilastirma_modu=_coerce_str(
                data.get("karsilastirma_modu"), defaults.karsilastirma_modu
            ),
            grup_anahtarlari=_coerce_str_list(data.get("grup_anahtarlari")),
            karsilastirma_alanlari=_coerce_str_list(data.get("karsilastirma_alanlari")),
            kosul_alani=_coerce_str(data.get("kosul_alani"), defaults.kosul_alani),
            kosul_degerleri=_coerce_str_list(data.get("kosul_degerleri")),
            zeytin_sutun_ayristir=_coerce_bool(
                data.get("zeytin_sutun_ayristir"), defaults.zeytin_sutun_ayristir
            ),
        )


def save_profile_json(profile: AnalizProfili, path: str | Path) -> Path:
    """Analiz profilini UTF-8 JSON dosyası olarak kaydeder."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(profile.to_dict(), indent=2, ensure_ascii=False)
    target.write_text(payload, encoding="utf-8")
    return target


def load_profile_json(path: str | Path) -> AnalizProfili:
    """JSON dosyasından `AnalizProfili` yükler."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Analiz profili dosyası bulunamadı: {source}")
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Geçersiz profil JSON biçimi (nesne bekleniyor): {source}")
    return AnalizProfili.from_dict(raw)


def list_saved_profiles(profiles_dir: str | Path) -> list[dict[str, Any]]:
    """Klasördeki kayıtlı JSON analiz profillerini özet bilgilerle listeler."""
    directory = Path(profiles_dir)
    if not directory.is_dir():
        return []

    summaries: list[dict[str, Any]] = []
    for json_path in sorted(directory.glob("*.json"), key=lambda p: p.name.lower()):
        try:
            profile = load_profile_json(json_path)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        summaries.append(
            {
                "path": str(json_path),
                "filename": json_path.name,
                "profil_adi": profile.profil_adi,
                "aciklama": profile.aciklama,
                "cihaz_modeli": f"{profile.cihaz_profili.marka} {profile.cihaz_profili.model}".strip(),
                "dalga_boyu_birimi": profile.dalga_boyu_birimi,
                "yansitim_olcegi": profile.yansitim_olcegi,
                "splice_modu": profile.splice_modu,
                "bolge_modu": profile.bolge_modu,
                "karsilastirma_modu": profile.karsilastirma_modu,
                "zeytin_sutun_ayristir": profile.zeytin_sutun_ayristir,
            }
        )
    return summaries
