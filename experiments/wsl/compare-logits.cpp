// Stream two fixed-input captures without loading the complete vocabulary history into RAM.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

struct capture {
    std::ifstream file;
    int32_t vocab = 0;
    int32_t token = 0;
    int32_t target = 0;
    std::vector<float> logits;

    explicit capture(const char * path) : file(path, std::ios::binary) {
        file.read((char *) &vocab, sizeof(vocab));
    }

    bool read() {
        logits.resize(vocab);
        file.read((char *) &token, sizeof(token));
        file.read((char *) &target, sizeof(target));
        file.read((char *) logits.data(), vocab*sizeof(float));
        return file.good() && token >= 0 && token < vocab && target >= -1 && target < vocab &&
            std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); });
    }
};

int main(int argc, char ** argv) {
    if (argc != 3) {
        return 1;
    }
    capture a(argv[1]), b(argv[2]);
    if (a.vocab <= 0 || a.vocab > 1000000 || a.vocab != b.vocab) {
        return 2;
    }
    puts("token,target,top1_match,rmse,max_abs,kl,nll_a,nll_b");
    while (a.file.peek() != EOF) {
        if (!a.read() || !b.read() || a.token != b.token || a.target != b.target) {
            return 3;
        }
        const auto am = std::max_element(a.logits.begin(), a.logits.end());
        const auto bm = std::max_element(b.logits.begin(), b.logits.end());
        double za = 0, zb = 0, weighted = 0, sq = 0, mx = 0;
        for (int i = 0; i < a.vocab; ++i) {
            const double x = a.logits[i], y = b.logits[i];
            const double p = std::exp(x - *am);
            za += p;
            zb += std::exp(y - *bm);
            weighted += p*(x - y);
            sq += (x - y)*(x - y);
            mx = std::max(mx, std::abs(x - y));
        }
        const double la = *am + std::log(za), lb = *bm + std::log(zb);
        const double kl = weighted/za + lb - la;
        const int t = a.target;
        printf("%d,%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g\n", a.token, t,
               (am - a.logits.begin()) == (bm - b.logits.begin()), std::sqrt(sq/a.vocab), mx, kl,
               t < 0 ? 0 : la - a.logits[t], t < 0 ? 0 : lb - b.logits[t]);
    }
    return a.file.bad() || b.file.peek() != EOF || b.file.bad() ? 4 : 0;
}
