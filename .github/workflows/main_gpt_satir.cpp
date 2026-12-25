#include "engine_core.hpp"
#include "transformer.hpp"
#include <cctype>
#include <chrono>
#include <filesystem>
#include <map>
#include <unordered_map>

// Kullanim: ./mini_gpt train 2000 [ai_agirligi] [seed]   (tekrar calistirinca kaldigi yerden devam eder)
//           ./mini_gpt chat [model.bin]
// v7.2: her 100 adimda dev_secim.txt uzerinde --chat birebir sayilir; en iyisi
// best_v7_2_seed{S}.bin olur (esitlikte dusuk dev kaybi). Toplam tavan 3500 adim.
// 5. arguman = sabir (varsayilan 10, 0 = kapali); erken durma en erken 2000. adimda.
const std::string DATA = "egitim.txt", DEV = "dev_secim_v4.txt";
constexpr size_t MAX_STEPS = 12000, MIN_STOP = 6000;
std::string CKPT = "mini_gpt_v3.bin";
constexpr size_t MAX_VOCAB = 3000, BATCH = 8;
constexpr uint32_t EOS = 0, UNK = 1, MAGIC = 0x47505433;

// Kelimeler ve noktalama ayri token olur
std::vector<std::string> split(std::string s) {
    const std::pair<const char*, const char*> norm[] = {
        {"\xC4\xB0", "i"}, {"\xE2\x80\x99", "'"}, {"\xE2\x80\x98", "'"} };   // İ ’ ‘
    for (const auto& [from, to] : norm)
        for (size_t p; (p = s.find(from)) != std::string::npos;) s.replace(p, std::string(from).size(), to);
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&] { if (!cur.empty()) out.push_back(cur); cur.clear(); };
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '\'' || c >= 128) cur += static_cast<char>(std::tolower(c));
        else { flush(); if (std::ispunct(c)) out.push_back(std::string(1, c)); }
    }
    flush();
    return out;
}

struct Tokenizer {
    std::vector<std::string> words;
    std::unordered_map<std::string, uint32_t> ids;
    void set(std::vector<std::string> w) {
        words = std::move(w); ids.clear();
        for (uint32_t i = 0; i < words.size(); ++i) ids[words[i]] = i;
    }
    void build(const std::vector<std::string>& lines) {
        std::map<std::string, size_t> count;
        for (const auto& l : lines) for (const auto& w : split(l)) ++count[w];
        std::vector<std::pair<std::string, size_t>> v(count.begin(), count.end());
        std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        std::vector<std::string> w = { "<eos>", "<unk>" };
        for (const auto& p : v) { if (w.size() >= MAX_VOCAB) break; w.push_back(p.first); }
        set(w);
    }
    std::vector<uint32_t> encode(const std::string& s) const {
        std::vector<uint32_t> out;
        for (const auto& w : split(s)) {
            auto it = ids.find(w);
            out.push_back(it == ids.end() ? UNK : it->second);
        }
        return out;
    }
};

template <class T> void put(std::ostream& o, const T& v) { o.write(reinterpret_cast<const char*>(&v), sizeof(T)); }
template <class T> T get(std::istream& i) { T v{}; i.read(reinterpret_cast<char*>(&v), sizeof(T)); return v; }

// Once gecici dosyaya yazar: yarida kesilirse eski kayit bozulmaz
void saveAll(const TransformerConfig& c, const Tokenizer& tok, const AdamW& opt) {
    {
        std::ofstream o(CKPT + ".tmp", std::ios::binary);
        put(o, MAGIC); put(o, c);
        for (const auto& w : tok.words) { put(o, static_cast<uint32_t>(w.size())); o.write(w.data(), w.size()); }
        opt.save(o);
        o.flush();
        if (!o) throw std::runtime_error("kayit yazilamadi");
    }
    std::error_code ec;
    std::filesystem::rename(CKPT + ".tmp", CKPT, ec);
    if (ec) {   // bazi Windows derleyicileri var olan dosyanin uzerine tasiyamaz
        std::filesystem::remove(CKPT + ".bak");         // onceki yedek (CKPT su an saglam)
        std::filesystem::rename(CKPT, CKPT + ".bak");   // eski kayit silinmez, yedege alinir
        std::filesystem::rename(CKPT + ".tmp", CKPT);   // basarisizsa hata firlatir
    }
}

std::vector<uint32_t> makeStream(const Tokenizer& tok, const std::vector<std::string>& lines) {
    std::vector<uint32_t> s = { EOS };
    for (const auto& l : lines) { auto e = tok.encode(l); s.insert(s.end(), e.begin(), e.end()); s.push_back(EOS); }
    return s;
}

// Her hedef token icin agirlik: "ai :" sonrasi cevap (ve <eos>) = w, gerisi 1
std::vector<float> aiWeights(const Tokenizer& tok, const std::vector<uint32_t>& s, size_t at, size_t len, float w) {
    std::vector<float> out;
    bool in = false;
    for (size_t i = 0; i < at + len + 1; ++i) {
        if (i > at) out.push_back(in ? w : 1.0f);
        if (s[i] == EOS) in = false;
        else if (i > 0 && tok.words[s[i]] == ":" && tok.words[s[i - 1]] == "ai") in = true;
    }
    return out;
}

// Akistan rastgele pencere secip ileri gecis yapar
TensorPtr sampleLoss(const Tokenizer& tok, const MiniGPT& m, const std::vector<uint32_t>& s, std::mt19937& rng, float w) {
    size_t len = std::min(m.config().blockSize, s.size() - 1);
    size_t at = std::uniform_int_distribution<size_t>(0, s.size() - len - 1)(rng);
    while (at > 0 && s[at] != EOS) --at;   // pencere satir basindan baslar
    std::vector<uint32_t> x(s.begin() + at, s.begin() + at + len), y(s.begin() + at + 1, s.begin() + at + len + 1);
    return Ops::crossEntropyLoss(m.forward(x), y, aiWeights(tok, s, at, len, w));
}

bool isPunct(const std::string& w) { return w.size() == 1 && std::ispunct(static_cast<unsigned char>(w[0])); }

std::string join(const std::vector<std::string>& words) {
    std::string out;
    for (const auto& w : words) { if (!out.empty() && !isPunct(w)) out += ' '; out += w; }
    return out;
}

// Son cumlede noktalama yoksa ekler (egitim satirlari noktalamayla biter)
std::string closeSentence(const std::string& q) {
    auto w = split(q);
    if (w.empty() || w.back() == "." || w.back() == "?" || w.back() == "!") return q;
    size_t first = w.size() - 1;
    while (first > 0 && w[first - 1] != "." && w[first - 1] != "?" && w[first - 1] != "!") --first;
    for (const char* k : { "what", "where", "when", "how", "who", "why", "can", "do", "does", "did", "is", "am", "are" })
        if (w[first] == k) return q + "?";
    return q + ".";
}

// Model ciktisinda durma: rol etiketi sizintisi ve tekrar. true = uretimi kes
bool mustStop(std::vector<std::string>& out) {
    const size_t n = out.size();
    if (n >= 2 && out[n - 1] == ":" && (out[n - 2] == "ai" || out[n - 2] == "user")) { out.resize(n - 2); return true; }
    if (out[n - 1] == "user") { out.pop_back(); return true; }
    if (n >= 2 && out[n - 1] == out[n - 2]) { out.pop_back(); return true; }
    for (size_t i = 0; i + 8 <= n; ++i)   // ayni 4'lu ikinci kez uretildi
        if (std::equal(out.end() - 4, out.end(), out.begin() + i)) { out.resize(n - 4); return true; }
    return false;
}

std::string reply(const Tokenizer& tok, const MiniGPT& model, std::string q) {
    q = closeSentence(q);
    const auto words = split(q);
    if (words.empty()) return "please say something.";
    // "my name is X": bilinmeyen isim modele sorulmadan kopyalanir
    for (size_t i = 0; i + 3 < words.size(); ++i)
        if (words[i] == "my" && words[i + 1] == "name" && words[i + 2] == "is" && !tok.ids.count(words[i + 3])
            && std::all_of(words.begin() + i + 4, words.end(), isPunct))
            return "nice to meet you, " + words[i + 3] + ".";
    for (const auto& w : words)
        if (!isPunct(w) && !tok.ids.count(w)) return "sorry, i do not know that word.";

    const auto& cfg = model.config();
    std::vector<uint32_t> ctx = { EOS }, p = tok.encode("user: " + q + " ai:");
    ctx.insert(ctx.end(), p.begin(), p.end());
    std::vector<std::string> out;
    for (int n = 0; n < 40; ++n) {
        const size_t len = std::min(ctx.size(), cfg.blockSize);
        auto logits = model.forward({ ctx.end() - len, ctx.end() });
        const float* row = &logits->data[(len - 1) * cfg.vocabSize];
        uint32_t best = EOS;   // en olasi token, <unk> haric
        for (uint32_t v = 2; v < cfg.vocabSize; ++v) if (row[v] > row[best]) best = v;
        if (best == EOS) break;
        ctx.push_back(best);
        out.push_back(tok.words[best]);
        if (mustStop(out)) break;
    }
    return out.empty() ? "sorry, i do not understand." : join(out);
}

std::string normKey(const std::string& s) {   // noktalama duyarsiz karsilastirma
    std::string out;
    for (const auto& w : split(s)) if (!isPunct(w)) out += w + ' ';
    return out;
}

// Tum dev satirlarinda cevap tokenlerinin ortalama kaybi (rastgele pencere yok)
float devLoss(const Tokenizer& tok, const MiniGPT& m, const std::vector<std::string>& dev) {
    double sum = 0; size_t n = 0;
    for (const auto& l : dev) {
        const auto at = l.find(" ai:");
        std::vector<uint32_t> s = { EOS }, p = tok.encode(l.substr(0, at + 4)), g = tok.encode(l.substr(at + 4));
        s.insert(s.end(), p.begin(), p.end());
        const size_t from = s.size() - 1;
        s.insert(s.end(), g.begin(), g.end()); s.push_back(EOS);
        if (s.size() - 1 > m.config().blockSize) continue;
        std::vector<uint32_t> x(s.begin(), s.end() - 1), y(s.begin() + 1, s.end());
        std::vector<float> w(y.size(), 0.0f);
        std::fill(w.begin() + from, w.end(), 1.0f);
        const size_t count = y.size() - from;
        sum += Ops::crossEntropyLoss(m.forward(x), y, w)->data[0] * count; n += count;
    }
    if (!n) throw std::runtime_error(DEV + ": olculebilir satir yok");
    return static_cast<float>(sum / n);
}

// degerlendir --chat ile ayni olcut: reply() ciktisi token token beklenen cevaba esit
size_t devExact(const Tokenizer& tok, const MiniGPT& m, const std::vector<std::string>& dev) {
    size_t ok = 0;
    for (const auto& l : dev) {
        const auto at = l.find(" ai:");
        std::string q = l.substr(0, at);
        if (q.rfind("user: ", 0) == 0) q = q.substr(6);
        ok += split(reply(tok, m, q)) == split(l.substr(at + 4));
    }
    return ok;
}

int run(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode != "train" && mode != "chat") { std::cout << "Kullanim: mini_gpt train [adim] [ai_agirligi] [seed] | chat\n"; return 1; }

    if (mode == "chat" && argc > 2) CKPT = argv[2];
    const std::string tag = "seed" + std::to_string(argc > 4 && std::stoul(argv[4]) ? std::stoul(argv[4]) : 42);
    const std::string BEST = "best_v8s_" + tag + ".bin", STATE = "best_v8s_" + tag + ".txt";
    if (mode == "train") CKPT = "mini_gpt_v8s_" + tag + ".bin";   // seedler birbirinden devam etmez
    std::vector<std::string> lines;
    std::ifstream data(DATA);
    for (std::string l; std::getline(data, l);) if (!l.empty() && l[0] != '#') lines.push_back(l);

    Tokenizer tok;
    TransformerConfig cfg;
    cfg.blockSize = 64; cfg.nLayer = 4; cfg.nHead = 4; cfg.nEmbd = 128;

    if (!std::filesystem::exists(CKPT) && std::filesystem::exists(CKPT + ".bak"))
        std::filesystem::rename(CKPT + ".bak", CKPT);   // yarim kalan kaydi geri al
    std::ifstream in(CKPT, std::ios::binary);
    const bool resume = in.is_open();
    if (resume) {   // ayarlar ve sozluk kayittan gelir, uyumsuzluk olmaz
        if (get<uint32_t>(in) != MAGIC) throw std::runtime_error("gecersiz kayit dosyasi");
        cfg = get<TransformerConfig>(in);
        std::vector<std::string> w(cfg.vocabSize);
        for (auto& s : w) { s.resize(get<uint32_t>(in)); in.read(&s[0], s.size()); }
        tok.set(w);
    } else {
        if (mode == "chat") throw std::runtime_error("once egitin: mini_gpt train");
        if (lines.empty()) throw std::runtime_error(DATA + " bulunamadi veya bos");
        tok.build(lines);
        cfg.vocabSize = tok.words.size();
    }

    const uint32_t seed = argc > 4 ? static_cast<uint32_t>(std::stoul(argv[4])) : 0;   // 0 = eski varsayilan
    MiniGPT model(cfg, seed ? seed : 42);
    AdamW opt(model.parameters(), 3e-3f, 0.9f, 0.999f, 1e-8f, 0.01f);
    if (resume && !opt.load(in)) throw std::runtime_error("kayit dosyasi eksik");
    in.close();
    std::mt19937 rng(static_cast<uint32_t>((seed ? seed : 2026) + opt.steps()));
    std::cout << "Sozluk: " << cfg.vocabSize << " | Parametre: " << model.parameterCount()
              << " | Adim: " << opt.steps() << "\n";

    if (mode == "train") {
        if (lines.empty()) throw std::runtime_error(DATA + " bulunamadi veya bos");
        // Dogrulama ayri dosyadan (dogrulama.txt) okunur, egitimde kullanilmaz
        std::vector<std::string> tr = lines, va;
        std::ifstream vf("dogrulama.txt");
        for (std::string l; std::getline(vf, l);) if (!l.empty() && l[0] != '#') va.push_back(l);
        if (va.empty()) std::cerr << "UYARI: dogrulama.txt yok veya bos, dogrulamasiz egitiliyor\n";
        const float aiW = argc > 3 ? std::stof(argv[3]) : 1.0f;
        auto trS = makeStream(tok, tr), vaS = makeStream(tok, va);
        const size_t want = argc > 2 ? std::stoul(argv[2]) : MAX_STEPS;
        const size_t done = opt.steps();
        const size_t steps = std::min(want, done < MAX_STEPS ? MAX_STEPS - done : 0);
        std::vector<std::string> dev;
        std::ifstream df(DEV);
        for (std::string l; std::getline(df, l);) if (!l.empty() && l[0] != '#' && l.find(" ai:") != std::string::npos) dev.push_back(l);
        const int patience = argc > 5 ? std::stoi(argv[5]) : 10;
        float bestLoss = 1e9f; long bestOk = -1; int bad = 0;
        if (!dev.empty()) {
            std::unordered_map<std::string, int> seen;
            for (const auto& l : lines) seen[normKey(l)] = 1;
            size_t leak = 0, oov = 0;
            for (const auto& l : dev) {
                leak += seen.count(normKey(l));
                for (const auto& w : split(l)) if (!tok.ids.count(w)) { ++oov; break; }
            }
            if (leak) std::cerr << "UYARI: " << leak << " dev satiri egitimde de var\n";
            if (oov) std::cerr << "UYARI: " << oov << " dev satirinda sozluk disi kelime var\n";
            std::ifstream bf(STATE);
            if (resume) bf >> bestOk >> bestLoss >> bad;
            else { std::filesystem::remove(BEST); std::filesystem::remove(STATE); }
            if (patience > 0 && bad >= patience && opt.steps() >= MIN_STOP) { std::cout << "erken durmustu\n"; return 0; }
        } else std::cerr << "UYARI: " << DEV << " yok, en iyi model yazilmayacak\n";
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 1; i <= steps; ++i) {
            opt.setLearningRate(3e-3f * std::min(1.0f, (opt.steps() + 1) / 100.0f));
            opt.zeroGrad();
            float loss = 0;
            for (size_t b = 0; b < BATCH; ++b) {
                auto l = sampleLoss(tok, model, trS, rng, aiW);
                loss += l->data[0] / BATCH;
                l->backward();
            }
            if (!std::isfinite(loss)) throw std::runtime_error("loss bozuldu, son saglam kayit korundu");
            opt.scaleGrad(1.0f / BATCH);
            opt.clipGradNorm(1.0f);
            opt.step();
            if (i % 100 == 0 || i == steps) {
                std::cout << "adim " << opt.steps() << " | egitim " << loss;
                if (!va.empty()) {
                    float v = 0;
                    for (int k = 0; k < 16; ++k) v += sampleLoss(tok, model, vaS, rng, 1.0f)->data[0] / 16;
                    std::cout << " | dogrulama " << v;
                }
                std::cout << " | " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " sn" << std::endl;
                saveAll(cfg, tok, opt);
                if (!dev.empty()) {
                    const float d = devLoss(tok, model, dev);
                    const long ok = static_cast<long>(devExact(tok, model, dev));
                    const bool better = ok > bestOk, tie = ok == bestOk && d < bestLoss;
                    if (better || tie) {
                        std::filesystem::copy_file(CKPT, BEST, std::filesystem::copy_options::overwrite_existing);
                        bestOk = ok; bestLoss = d;
                    }
                    bad = better ? 0 : bad + 1;   // sabir yalniz birebir artisiyla sifirlanir
                    std::ofstream(STATE) << bestOk << ' ' << bestLoss << ' ' << bad << '\n';
                    std::cout << "  dev " << ok << "/" << dev.size() << " (kayip " << d << ") | en iyi " << bestOk << std::endl;
                    if (patience > 0 && bad >= patience && opt.steps() >= MIN_STOP) { std::cout << "erken durdu\n"; break; }
                }
            }
        }
        return 0;
    }

    for (std::string q; std::cout << "You: " && std::getline(std::cin, q) && q != "quit";)
        std::cout << "AI : " << reply(tok, model, q) << "\n";
    return 0;
}

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const std::exception& e) { std::cerr << "HATA: " << e.what() << "\n"; return 1; }
}
