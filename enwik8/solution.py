"""Online byte PPM with long-match and word-prefix caches. Requires C++17."""
import ctypes
import subprocess
import tempfile


SOURCE = r'''
#include <cmath>
#include <vector>
using namespace std;

// A trie edge stores its continuation count and last position. Root = 0.
struct Node {
    int child, next, suffix, pos;
    unsigned byte:8, count:24;
};
vector<Node> tree(1);
vector<unsigned char> text;
int state, match, run, last[1 << 18];
unsigned word;

void add(unsigned b) {
    last[word] = text.size();
    unsigned c = b | 32;
    word = c >= 'a' && c <= 'z' ? (word * 317 + c) % (1 << 18) : 0;
    text.push_back(b);
    int n = text.size(), link = 0;
    // Add missing transitions, then count only the longest existing match.
    for (int s = state;; s = tree[s].suffix) {
        int *edge = &tree[s].child;
        while (*edge && tree[*edge].byte != b) edge = &tree[*edge].next;
        int x = *edge;
        if (x) {
            *edge = tree[x].next;
            tree[x].next = tree[s].child;
        } else {
            x = tree.size();
            tree.push_back({0, tree[s].child, 0, n, b, 0});
        }
        tree[s].child = x;
        if (link) tree[link].suffix = x;
        ++tree[x].count;
        if (tree[x].count > 1 || !s) {
            state = x;
            break;
        }
        link = x;
    }
    bool copy = match && text[match] == b;
    run = copy ? run + 1 : 0;
    match = copy ? match + 1 : tree[state].pos;
    if (match == n) match = 0;
    tree[state].pos = n;
}

extern "C" void fit(const unsigned char *data, int n) {
    tree.reserve(n + n/8 + 256);
    for (int i = 0; i < n; ++i) add(data[i]);
}

extern "C" void predict(int previous, double *p) {
    if (previous >= 0) add(previous);
    for (int b = 0; b < 256; ++b) p[b] = 0;
    double mass = 1, weight[256];
    for (int s = state;; s = tree[s].suffix) {
        // Discount rare bytes; pass unused probability to the shorter suffix.
        double total = 0, escape = 0;
        for (int i = tree[s].child; i; i = tree[i].next) {
            Node &x = tree[i];
            weight[x.byte] = x.count - .92 + 3 * (text.size() - x.pos < 5000);
            total += weight[x.byte];
            escape += 3;
        }
        if (total) {
            mass /= total + escape;
            for (int i = tree[s].child; i; i = tree[i].next)
                p[tree[i].byte] += mass * weight[tree[i].byte];
            mass *= escape;
        }
        if (!s) break;
    }
    if (run > 4) p[text[match]] += .05 * (run - 4);
    int i = last[word];
    if (word && i && text.size() - i < 10000) p[text[i]] += .12;
    for (int b = 0; b < 256; ++b) p[b] = pow(p[b] + mass/256 + 1e-12, 1.1);
}
'''


def train(path):
    with tempfile.TemporaryDirectory() as tmp:
        lib = f'{tmp}/ppm.so'
        subprocess.run(['c++', '-std=c++17', '-O3', '-shared', '-fPIC', '-x', 'c++', '-', '-o', lib],
                       input=SOURCE.encode(), check=True)
        model = ctypes.CDLL(lib)
    model.fit.restype = model.predict.restype = None
    data = path.read_bytes()
    model.fit(data, len(data))
    weights = (ctypes.c_double * 256)()

    def predict(previous):
        model.predict(-1 if previous is None else previous, weights)
        return weights[:]

    return predict
