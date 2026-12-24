#define main app_main
#include "main_gpt.cpp"
#undef main
#include <set>

// Kullanim: degerlendir [dosya] [-v] [--raw|--chat] [--model=best_val.bin]
// --raw (varsayilan): yalniz model. --chat: reply() yolu, tum korumalarla. ai-loss her iki modda ham modeldir.
// birebir: cevabin tamami ayni. slot: beklenen cevaptaki TUM anahtar kelimeler uretilen cevapta geciyor.
// "# A..." gibi basliklar kategoriyi belirler; baslik yoksa hepsi "-" sayilir.
const std::set<std::string> ANAHTAR = {
    // isim, yemek, icecek, renk
    "tom","anna","sam","lucy","ben","maria","john","emma","leo","sara",
    "pizza","rice","soup","bread","fish","salad","pasta","chicken","apples","eggs",
    "water","tea","coffee","milk","orange","juice",
    "red","blue","green","yellow","black","white","pink","brown",
    // sehir, meslek, hayvan, gun
    "london","paris","rome","istanbul","tokyo","madrid","berlin","cairo",
    "teacher","doctor","student","driver","cook","nurse","farmer",
    "dog","cat","bird","rabbit",
    "monday","tuesday","wednesday","thursday","friday","saturday","sunday",
    // duygu ve temel kalip cevaplari
    "rest","something","coat","shade","friend","hear",
    "hi","fine","core","welcome","goodbye","need","morning","night"};

struct Skor { int n = 0, birebir = 0, slotN = 0, slot = 0, tokenN = 0; double kayip = 0; };

void yaz(const std::string& ad, const Skor& s) {
    printf("  %-6s ai-loss %.3f | birebir %d/%d (%%%.1f) | slot %d/%d (%%%.1f)\n", ad.c_str(),
           s.kayip / std::max(1, s.tokenN), s.birebir, s.n, 100.0 * s.birebir / std::max(1, s.n),
           s.slot, s.slotN, 100.0 * s.slot / std::max(1, s.slotN));
}

int main(int argc, char** argv) {
    std::string dosya = "dogrulama.txt";
    bool ayrinti = false, chat = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-v") ayrinti = true;
        else if (a == "--chat") chat = true;
        else if (a == "--raw") chat = false;
        else if (a.rfind("--model=", 0) == 0) CKPT = a.substr(8);
        else if (a.rfind("--", 0) == 0) { std::cerr << "HATA: bilinmeyen secenek " << a << "\n"; return 1; }
        else dosya = a;
    }
    std::cout << (chat ? "[chat] " : "[raw] ") << dosya << " | " << CKPT << "\n";

    std::ifstream in(CKPT, std::ios::binary);
    if (!in || get<uint32_t>(in) != MAGIC) { std::cerr << "HATA: " << CKPT << " yok veya gecersiz\n"; return 1; }
    auto cfg = get<TransformerConfig>(in);
    std::vector<std::string> w(cfg.vocabSize);
    for (auto& s : w) { s.resize(get<uint32_t>(in)); in.read(&s[0], s.size()); }
    Tokenizer tok; tok.set(w);
    MiniGPT m(cfg, 42);
    AdamW o(m.parameters());
    if (!o.load(in)) { std::cerr << "HATA: kayit dosyasi eksik\n"; return 1; }

    std::ifstream f(dosya);
    if (!f) { std::cerr << "HATA: " << dosya << " acilamadi\n"; return 1; }
    std::map<std::string, Skor> kat;
    Skor toplam;
    std::string k = "-";
    const size_t V = cfg.vocabSize;
    for (std::string l; std::getline(f, l);) {
        if (l.empty() || l == "\r") continue;
        if (l[0] == '#') { if (l.size() > 2) k = l.substr(2, 1); continue; }
        auto at = l.find(" ai:");
        if (at == std::string::npos) { std::cerr << "UYARI: atlandi: " << l << "\n"; continue; }
        auto p = tok.encode(l.substr(0, at + 4)), g = tok.encode(l.substr(at + 4));
        std::vector<uint32_t> c = { EOS };
        c.insert(c.end(), p.begin(), p.end());
        auto t = g; t.push_back(EOS);
        std::vector<uint32_t> full = c;
        full.insert(full.end(), t.begin(), t.end()); full.pop_back();
        if (full.size() > cfg.blockSize) { std::cerr << "UYARI: cok uzun, atlandi: " << l << "\n"; continue; }
        if (std::count(full.begin(), full.end(), UNK)) std::cerr << "UYARI: sozluk disi kelime: " << l << "\n";

        Skor s;
        s.n = 1;
        auto lg = m.forward(full);
        for (size_t i = 0; i < t.size(); ++i) {
            const float* r = &lg->data[(c.size() - 1 + i) * V];
            double mx = r[0], top = 0;
            for (size_t v = 1; v < V; ++v) mx = std::max<double>(mx, r[v]);
            for (size_t v = 0; v < V; ++v) top += std::exp(r[v] - mx);
            s.kayip += -(r[t[i]] - mx - std::log(top));
            ++s.tokenN;
        }

        std::vector<uint32_t> out;
        for (int n = 0; !chat && n < 40; ++n) {
            const size_t len = std::min(c.size(), cfg.blockSize);   // chat ile ayni pencere
            auto x = m.forward({ c.end() - len, c.end() });
            const float* r = &x->data[(len - 1) * V];
            uint32_t b = EOS;
            for (uint32_t v = 2; v < V; ++v) if (r[v] > r[b]) b = v;
            if (b == EOS) break;
            out.push_back(b); c.push_back(b);
        }
        std::string soru = l.substr(0, at), metin;
        if (soru.rfind("user: ", 0) == 0) soru = soru.substr(6);
        if (chat) {
            metin = reply(tok, m, soru);
            out = tok.encode(metin);
        } else
            for (uint32_t id : out) metin += tok.words[id] + " ";
        s.birebir = split(metin) == split(l.substr(at + 4));

        bool var = false, tamam = true;
        for (uint32_t id : g) if (ANAHTAR.count(tok.words[id])) {
            var = true;
            if (std::find(out.begin(), out.end(), id) == out.end()) tamam = false;
        }
        s.slotN = var; s.slot = var && tamam;

        if (ayrinti && !s.birebir) {
            std::cout << "[" << k << (s.slot ? ", slot ok] " : "] ") << l << "\n      -> " << metin << "\n";
        }
        for (Skor* h : { &kat[k], &toplam }) {
            h->n += s.n; h->birebir += s.birebir; h->slotN += s.slotN; h->slot += s.slot;
            h->tokenN += s.tokenN; h->kayip += s.kayip;
        }
    }
    for (const auto& x : kat) yaz(x.first, x.second);
    yaz("TOPLAM", toplam);
}
