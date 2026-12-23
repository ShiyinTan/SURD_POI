// A chronological observation index. Only advance() consumes events. At a
// query, the only externally supplied trajectory is its already known prefix.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace py = pybind11;
using I = int64_t;
using namespace std;
using Counter = unordered_map<int, int>;
using Point = array<double, 3>;
using Cell = array<int, 3>;
using Rank = pair<int, int>;
using Features = array<float, 104>; // SURD columns are appended in Python.
template <class T> using Buffer = py::array_t<T, py::array::c_style | py::array::forcecast>;
enum Column {
    F_trip,
    F_trip_share,
    F_last,
    F_last_ratio,
    F_last_cat,
    F_last_direct,
    F_last_pair,
    F_from_clock,
    F_direct_timed,
    F_direct_fresh,
    F_direct_ratio,
    F_pair_lift,
    F_cat_lift,
    F_pop,
    F_visitors,
    F_arrivals,
    F_starts,
    F_departures,
    F_net,
    F_arr_share,
    F_out_share,
    F_days,
    F_origin_pop,
    F_origin_out,
    F_direct,
    F_back,
    F_pair,
    F_pair_share,
    F_from_cat,
    F_to_cat,
    F_cat_pair,
    F_cat_pop,
    F_cat_arr_share,
    F_cat_share,
    F_same_cat,
    F_same,
    F_history,
    F_first,
    F_length,
    F_hour,
    F_weekend,
    F_gap,
    F_step,
    F_local,
    F_local_share,
    F_distance,
    F_geo_known,
    F_geo_first,
    F_memory,
    F_u_last,
    F_u_last_rate,
    F_u_last_age,
    F_u_last_local,
    F_u_last_cat,
    F_u_last_direct,
    F_u_last_from_cat,
    F_u_prior,
    F_u_prior_stop,
    F_recent_stop,
    F_u_recent_arr,
    F_u_depart_recent,
    F_u_to_cat,
    F_u_eta,
    F_u_dow_match,
    F_u_commute,
    F_u_trips,
    F_u_owner,
    F_u_last_support,
    F_u_freq,
    F_u_entropy,
    F_u_now_rate,
    F_u_rank,
    F_u_ends_rank,
    F_u_seen,
    F_u_share,
    F_u_pop_share,
    F_u_arrive,
    F_u_start,
    F_u_out,
    F_u_balance,
    F_u_stop,
    F_u_arr_share,
    F_u_out_share,
    F_u_direct,
    F_u_reverse,
    F_u_origin,
    F_u_cat,
    F_u_cat_arr,
    F_u_cat_pair,
    F_u_from_cat,
    F_u_position,
    F_u_age,
    F_u_since,
    F_u_recent,
    F_u_dow,
    F_u_hour,
    F_u_lag,
    F_u_now,
    F_u_now_share,
    F_u_hour_dep,
    F_u_timed,
    F_u_match,
    F_u_near,
    F_u_km
};
static_assert(F_u_km == 103);
constexpr double day = 86400.;
double hour(I t) {
    return (t % 86400) / 3600.;
}
int weekday(I t) {
    return (t / 86400 + 3) % 7;
}
double gap(double x, double y) {
    return abs(fmod(x - y + 36., 24.) - 12.);
}
bool valid(Point p) {
    return isfinite(p[0]);
}
double km(Point a, Point b) {
    double r = 0;
    for (int d = 0; d < 3; d++)
        r += (a[d] - b[d]) * (a[d] - b[d]);
    return 6371. * sqrt(r);
}
Cell cell(Point a) {
    return {int(floor(a[0] * 3200)), int(floor(a[1] * 3200)), int(floor(a[2] * 3200))};
}
int count_of(const Counter &h, int j) {
    auto it = h.find(j);
    return it == h.end() ? 0 : it->second;
}
template <class T> void truncate_best(vector<T> &a, size_t n) {
    if (a.size() > n) {
        nth_element(a.begin(), a.begin() + n, a.end());
        a.resize(n);
    }
}
struct Visit {
    I t;
    int u, p, c, trail, slot, from;
    I dep;
    Point xyz;
    bool stopped = false;
};
struct Place {
    int visits = 0, arrivals = 0, departures = 0, stops = 0, cat = -1;
    I last = 0;
    Point xyz = {NAN, NAN, NAN};
    array<int, 24> dep_clock{}, clock{};
    Counter direct, reverse, cooccur, to_category, terminal;
    vector<int> outgoing;
    unordered_set<int> users;
};
struct Category {
    int pop = 0, arr = 0, stops = 0;
    Counter out, pair;
};

class Stream {
    int n;
    vector<Visit> events;
    vector<int> order;
    size_t cursor = 0, expiry = 0;
    I previous = INT64_MIN;
    vector<Place> place;
    vector<Category> category;
    vector<vector<int>> person;
    vector<int> latest;
    map<Cell, vector<int>> cells;
    set<Rank> popularity;
    void expire(I before) {
        while (expiry < cursor && events[order[expiry]].t + 86400 < before) {
            int i = order[expiry++];
            auto &e = events[i];
            if (e.from >= 0 && latest[e.trail] == i) {
                e.stopped = true;
                place[e.p].stops++;
                category[e.c].stops++;
                place[e.from].terminal[e.p]++;
            }
        }
    }
    void observe(int i) {
        const Visit &e = events[i];
        Place &s = place[e.p];
        latest[e.trail] = i;
        if (!valid(s.xyz) && valid(e.xyz)) {
            s.xyz = e.xyz;
            if (e.p < n)
                cells[cell(s.xyz)].push_back(e.p);
        }
        if (e.p < n) {
            popularity.erase({-s.visits, e.p});
            popularity.emplace(-s.visits - 1, e.p);
        }
        s.visits++;
        s.cat = e.c;
        s.last = e.t;
        s.users.insert(e.u);
        s.clock[int(hour(e.t))]++;
        category[e.c].pop++;
        person[e.u].push_back(i);
        // Build symmetric co-visitation only from strictly earlier steps.
        for (int j = i - 1; j >= i - e.slot; j--) {
            if (events[j].t >= e.t)
                continue;
            int id = events[j].p;
            place[id].cooccur[e.p]++;
            s.cooccur[id]++;
        }
        if (e.from < 0)
            return;
        auto &src = place[e.from];
        int c = events[i - 1].c;
        s.arrivals++;
        s.dep_clock[int(hour(e.dep))]++;
        src.departures++;
        src.direct[e.p]++;
        src.outgoing.push_back(i);
        s.reverse[e.from]++;
        src.to_category[e.c]++;
        category[c].out[e.p]++;
        category[c].pair[e.c]++;
        category[e.c].arr++;
    }
    void advance(I before) {
        if (before < previous)
            throw invalid_argument("non-monotonic query cutoff");
        while (cursor < order.size() && events[order[cursor]].t < before) {
            int i = order[cursor];
            expire(events[i].t);
            observe(i);
            ++cursor;
        }
        expire(before);
        previous = before;
    }
    void retrieve(const Visit &q, int begin, int end, vector<int> &ids) {
        for (int i = begin; i <= end; i++)
            ids.push_back(events[i].p);
        for (int i : person[q.u])
            ids.push_back(events[i].p);
        auto it = popularity.begin();
        for (int k = 0; k < 24 && it != popularity.end(); ++k, ++it)
            ids.push_back(it->second);
        auto include = [&](const Counter &c, int k) {
            vector<Rank> tmp;
            for (auto [p, x] : c)
                if (p < n)
                    tmp.emplace_back(-x, p);
            truncate_best(tmp, k);
            for (auto [_, p] : tmp)
                ids.push_back(p);
        };
        include(place[q.p].direct, 24);
        include(place[q.p].reverse, 12);
        include(place[q.p].cooccur, 12);
        include(category[q.c].out, 12);
        if (valid(q.xyz)) {
            vector<pair<double, int>> tmp;
            auto [x, y, z] = cell(q.xyz);
            for (int i = x - 1; i <= x + 1; i++)
                for (int j = y - 1; j <= y + 1; j++)
                    for (int k = z - 1; k <= z + 1; k++) {
                        auto found = cells.find({i, j, k});
                        if (found != cells.end())
                            for (int p : found->second)
                                tmp.emplace_back(km(place[p].xyz, q.xyz), p);
                    }
            truncate_best(tmp, 32);
            for (auto [_, p] : tmp)
                ids.push_back(p);
        }
        sort(ids.begin(), ids.end());
        ids.erase(lower_bound(ids.begin(), ids.end(), n), ids.end());
        ids.erase(unique(ids.begin(), ids.end()), ids.end());
        // An empty group uses a non-POI sentinel which can never be a hit.
        if (ids.empty())
            ids.push_back(-1);
    }
    // Nonzeros of the user, trail, co-visit and compact-support spatial kernels.
    // Independent of labels, score order and any budget. The dense field is
    // evaluated on every column, including those without any of these signals.
    void support(const Visit &q, int start, int end, vector<int> &ids) {
        for (int i = start; i <= end; ++i)
            ids.push_back(events[i].p);
        for (int i : person[q.u])
            ids.push_back(events[i].p);
        for (auto [p, _] : place[q.p].cooccur)
            ids.push_back(p);
        if (valid(q.xyz)) {
            auto [x, y, z] = cell(q.xyz);
            for (int i = x - 1; i <= x + 1; ++i)
                for (int j = y - 1; j <= y + 1; ++j)
                    for (int k = z - 1; k <= z + 1; ++k) {
                        auto found = cells.find({i, j, k});
                        if (found != cells.end())
                            for (int p : found->second)
                                if (km(q.xyz, place[p].xyz) <= .25)
                                    ids.push_back(p);
                    }
        }
        sort(ids.begin(), ids.end());
        ids.erase(lower_bound(ids.begin(), ids.end(), n), ids.end());
        ids.erase(unique(ids.begin(), ids.end()), ids.end());
    }
    void query(int end, I before, vector<int> &ids, vector<Features> &out, bool field = false) {
        const auto &q = events.at(end);
        if (q.t >= before)
            throw invalid_argument("prefix includes a tied or future check-in");
        int start = end - min(q.slot, 49), len = end - start + 1;
        auto &origin = place[q.p];
        int c = q.c, p = q.p;
        const double h = hour(q.t);
        const int dow = weekday(q.t);
        const I now = before - 1;
        if (field)
            support(q, start, end, ids);
        else
            retrieve(q, start, end, ids);
        size_t base = out.size();
        out.resize(base + ids.size());
        if (ids.empty() || ids[0] < 0)
            return;
        unordered_map<int, int> pos;
        unordered_set<int> prefix;
        for (int i = start; i < end; i++)
            prefix.insert(events[i].p);
        for (size_t k = 0; k < ids.size(); k++) {
            int j = ids[k];
            pos[j] = k;
            const auto &s = place[j];
            int cl = s.cat;
            if (cl < 0)
                for (int i = end; i >= start; --i)
                    if (events[i].p == j) {
                        cl = events[i].c;
                        break;
                    }
            if (cl < 0)
                throw logic_error("unobserved candidate");
            const auto &ct = category[cl];
            auto &f = out[base + k];
            double pop = s.visits, arr = s.arrivals;
            int direct = count_of(origin.direct, j), back = count_of(origin.reverse, j);
            f[F_trip] = count_of(origin.cooccur, j);
            f[F_trip_share] = f[F_trip] / (pop + 1);
            f[F_last] = s.stops;
            f[F_last_ratio] = (s.stops + .5) / (pop + 1);
            f[F_last_cat] = (ct.stops + .5) / (ct.pop + 1);
            f[F_last_direct] = count_of(origin.terminal, j);
            f[F_last_pair] = f[F_last_direct] / (direct + 1);
            for (int t = -1; t <= 1; t++)
                f[F_from_clock] += s.dep_clock[(int(h) + t + 24) % 24];
            f[F_direct_ratio] = direct / double(max(1, origin.departures));
            f[F_pair_lift] = (direct + back) / (pop + 5);
            f[F_cat_pair] = count_of(category[c].pair, cl);
            f[F_cat_lift] = (f[F_cat_pair] + .1) / (ct.pop + 5);
            f[F_pop] = pop;
            f[F_visitors] = s.users.size();
            f[F_arrivals] = arr;
            f[F_starts] = pop - arr;
            f[F_departures] = s.departures;
            f[F_net] = arr - s.departures;
            f[F_arr_share] = (arr + .5) / (pop + 1);
            f[F_out_share] = (s.departures + .5) / (pop + 1);
            f[F_days] = (prefix.count(j) || j == p || !s.last) ? NAN : (now - s.last) / day;
            f[F_origin_pop] = origin.visits;
            f[F_origin_out] = origin.departures;
            f[F_direct] = direct;
            f[F_back] = back;
            f[F_pair] = direct + back;
            f[F_pair_share] = (direct + back) / (pop + 1);
            f[F_from_cat] = count_of(category[c].out, j);
            f[F_to_cat] = count_of(origin.to_category, cl);
            f[F_cat_pop] = ct.pop;
            f[F_cat_arr_share] = (ct.arr + 1.) / (ct.pop + 2);
            f[F_cat_share] = pop / (ct.pop + 1.);
            f[F_same_cat] = cl == c;
            f[F_same] = j == p;
            f[F_history] = prefix.count(j);
            f[F_first] = j == events[start].p;
            f[F_length] = len;
            f[F_hour] = h;
            f[F_weekend] = dow >= 5;
            f[F_gap] = len > 1 ? log1p((q.t - events[end - 1].t) / 3600.) : 0.;
            f[F_step] = len > 1 ? log1p(km(q.xyz, events[end - 1].xyz)) : NAN;
            for (int t = 0; t < 4; t++)
                f[F_local] += s.clock[(int(h) + t) % 24];
            f[F_local_share] = (f[F_local] + .5) / (pop + 3);
            f[F_distance] = km(q.xyz, s.xyz);
            f[F_geo_known] = valid(s.xyz);
            f[F_geo_first] = km(s.xyz, events[start].xyz);
            for (int id :
                 {F_u_last_age, F_u_age, F_u_since, F_u_hour, F_u_lag, F_u_hour_dep, F_u_near, F_u_km})
                f[id] = NAN;
        }
        for (int i : origin.outgoing) {
            auto &e = events[i];
            auto it = pos.find(e.p);
            if (it == pos.end())
                continue;
            auto &f = out[base + it->second];
            f[F_direct_timed] += exp(-gap(hour(e.dep), h) / 2.);
            f[F_direct_fresh] += exp((e.t - now) / (day * 45));
        }
        prefix.insert(p);
        Counter visits, stops, cat_vis, cat_arr, cat_stop, cat_from, cat_direct;
        vector<Point> known;
        int memory = 0, max_vis = 0, max_stop = 0;
        const auto &history = person[q.u];
        for (auto it = history.rbegin(); it != history.rend(); ++it) {
            const auto &e = events[*it];
            if (e.trail == q.trail)
                continue; // prefix has its own features
            ++memory;
            const int j = e.p;
            if (++visits[j] == 1 && valid(place[j].xyz))
                known.push_back(place[j].xyz);
            max_vis = max(max_vis, visits[j]);
            cat_vis[e.c]++;
            bool arr = e.from >= 0;
            bool same_c = arr && events[*it - 1].c == c;
            if (arr) {
                cat_arr[e.c]++;
                if (same_c)
                    cat_from[e.c]++;
                if (e.from == p)
                    cat_direct[e.c]++;
                if (pos.count(e.from)) {
                    auto &f = out[base + pos.at(e.from)];
                    f[F_u_out]++;
                    if (e.p == p)
                        f[F_u_reverse]++;
                }
            }
            if (e.stopped) {
                cat_stop[e.c]++;
                max_stop = max(max_stop, ++stops[j]);
            }
            if (!pos.count(j))
                continue; // observe OOV events but never output them
            auto &f = out[base + pos.at(j)];
            double age = (now - e.t) / day, dt = gap(hour(e.dep), h), lag = fmod(hour(e.t) - h + 24, 24.);
            if (e.stopped) {
                f[F_u_last_age] = fmin(f[F_u_last_age], age);
                f[F_u_last_local] += exp(-dt);
                f[F_u_last_direct] += e.from == p;
                f[F_u_last_from_cat] += same_c;
                f[F_recent_stop] += exp(-age / 10.);
            }
            if (arr) {
                f[F_u_arrive]++;
                f[F_u_direct] += e.from == p;
                f[F_u_from_cat] += same_c;
                f[F_u_recent_arr] += exp(-age / 30);
                f[F_u_depart_recent] += exp(-age / 30 - dt);
                f[F_u_trips] += prefix.count(e.from);
                f[F_u_hour_dep] = fmin(f[F_u_hour_dep], dt);
                f[F_u_timed] += dt < 2;
                f[F_u_match] += exp(-dt) * (1 + same_c);
                f[F_u_near] = fmin(f[F_u_near], km(q.xyz, place[e.from].xyz));
            }
            if (lag < 6)
                f[F_u_eta] += exp(-lag / 2);
            if (weekday(e.t) == dow) {
                f[F_u_dow]++;
                f[F_u_dow_match] += exp(-dt);
            }
            if ((weekday(e.t) < 5) == (dow < 5))
                f[F_u_commute] += exp(-gap(hour(e.t), h + 1));
            f[F_u_now_rate] += lag < 2;
            f[F_u_position] += e.slot == len;
            f[F_u_age] = fmin(f[F_u_age], age);
            f[F_u_since] = fmin(f[F_u_since], memory);
            f[F_u_recent] += exp(-age / 14);
            f[F_u_hour] = fmin(f[F_u_hour], gap(hour(e.t), h));
            f[F_u_lag] = fmin(f[F_u_lag], lag);
            f[F_u_now] += lag < 3;
        }
        double entropy = 0.;
        vector<int> vcounts, scounts;
        for (auto [j, v] : visits) {
            vcounts.push_back(v);
            entropy += pow(v / double(memory), 2);
        }
        for (auto [j, s] : stops)
            scounts.push_back(s);
        sort(vcounts.begin(), vcounts.end());
        sort(scounts.begin(), scounts.end());
        for (size_t k = 0; k < ids.size(); k++) {
            int j = ids[k];
            auto &f = out[base + k];
            const auto &s = place[j];
            int cl = s.cat;
            if (cl < 0)
                for (int i = end; i >= start; --i)
                    if (events[i].p == j) {
                        cl = events[i].c;
                        break;
                    }
            double v = count_of(visits, j), z = count_of(stops, j);
            f[F_memory] = memory;
            f[F_u_last] = z;
            f[F_u_last_rate] = (z + .5) / (v + 1);
            f[F_u_last_cat] = count_of(cat_stop, cl);
            f[F_u_prior] = (v + .1) / (max_vis + .1);
            f[F_u_prior_stop] = (z + .1) / (max_stop + .1);
            f[F_u_to_cat] = count_of(cat_direct, cl);
            f[F_u_owner] = v / (s.visits + 2);
            f[F_u_last_support] = z / (s.stops + 1);
            f[F_u_cat] = count_of(cat_vis, cl);
            f[F_u_freq] = v / (1 + f[F_u_cat]);
            f[F_u_entropy] = entropy;
            f[F_u_now_rate] /= (v + 1);
            f[F_u_rank] = vcounts.end() - upper_bound(vcounts.begin(), vcounts.end(), v);
            f[F_u_ends_rank] = scounts.end() - upper_bound(scounts.begin(), scounts.end(), z);
            f[F_u_seen] = v;
            f[F_u_share] = v / max(memory, 1);
            f[F_u_pop_share] = v / (s.visits + .01);
            f[F_u_start] = v - f[F_u_arrive];
            f[F_u_balance] = f[F_u_arrive] - f[F_u_out];
            f[F_u_stop] = v - f[F_u_out];
            f[F_u_arr_share] = (f[F_u_arrive] + .5) / (v + 1);
            f[F_u_out_share] = (f[F_u_out] + .5) / (v + 1);
            f[F_u_origin] = count_of(visits, p);
            f[F_u_cat_arr] = count_of(cat_arr, cl);
            f[F_u_cat_pair] = count_of(cat_from, cl);
            f[F_u_now_share] = f[F_u_now] / (v + .5);
            if (valid(s.xyz))
                for (auto x : known)
                    f[F_u_km] = fmin(f[F_u_km], km(s.xyz, x));
        }
    }

  public:
    Stream(Buffer<I> tape, Buffer<double> geo, Buffer<I> stream, int npoi) : n(npoi) {
        auto a = tape.unchecked<2>();
        auto g = geo.unchecked<2>();
        auto ix = stream.unchecked<1>();
        if (a.shape(1) != 7 || g.shape(1) != 3 || a.shape(0) != g.shape(0) || n < 1)
            throw invalid_argument("invalid tape");
        int np = n, nc = 1, nu = 1, nt = 1;
        int m = a.shape(0);
        for (int i = 0; i < m; i++) {
            int u = a(i, 1), j = a(i, 2), c = a(i, 3), tr = a(i, 4), slot = a(i, 5);
            bool edge = a(i, 6);
            if (min({u, j, c, tr, slot}) < 0 || max({u, j, c, tr}) >= m || slot > i ||
                (slot && (events.back().trail != tr || events.back().slot + 1 != slot)) ||
                (edge && (!slot || a(i - 1, 0) >= a(i, 0))))
                throw invalid_argument("invalid event or transition");
            np = max(np, j + 1);
            nc = max(nc, c + 1);
            nu = max(nu, u + 1);
            nt = max(nt, tr + 1);
            events.push_back({a(i, 0),
                              u,
                              j,
                              c,
                              tr,
                              slot,
                              edge ? int(a(i - 1, 2)) : -1,
                              edge ? a(i - 1, 0) : a(i, 0),
                              {g(i, 0), g(i, 1), g(i, 2)}});
        }
        vector<bool> seen(m);
        for (int k = 0; k < ix.shape(0); k++) {
            I i = ix(k);
            if (i < 0 || i >= m || seen[i] || (k && events[i].t < events[order.back()].t) ||
                (events[i].slot > 0 && !seen[i - 1]))
                throw invalid_argument("incomplete or unsorted stream");
            order.push_back(int(i));
            seen[i] = true;
        }
        place.resize(np);
        category.resize(nc);
        person.resize(nu);
        latest.assign(nt, -1);
    }
    // Dense mass at every eligible POI, plus ragged residual features.
    py::tuple field_batch(Buffer<I> last, Buffer<I> cut, Buffer<I> dictionary) {
        auto end = last.unchecked<1>();
        auto before = cut.unchecked<1>();
        auto vocab = dictionary.unchecked<1>();
        if (end.shape(0) != before.shape(0))
            throw invalid_argument("unaligned inputs");
        for (int j = 0; j < vocab.shape(0); ++j)
            if (vocab(j) < 0 || vocab(j) >= n || (j && vocab(j) <= vocab(j - 1)))
                throw invalid_argument("bad dictionary");
        py::array_t<float> mass({end.shape(0), vocab.shape(0)});
        auto dst = mass.mutable_unchecked<2>();
        vector<int> ids, groups, local;
        vector<Features> x;
        vector<I> observed;
        for (int i = 0; i < end.shape(0); i++) {
            advance(before(i));
            local.clear();
            query(end(i), before(i), local, x, true);
            const auto &q = events.at(end(i));
            for (int j = 0; j < vocab.shape(0); ++j) {
                const auto &s = place[vocab(j)];
                double d = km(q.xyz, s.xyz);
                double proximity = isfinite(d) ? 1. / (1. + d) : .15;
                dst(i, j) = (.025 + s.stops + .12 * s.arrivals + .015 * s.visits)
                            * (.1 + proximity);
            }
            ids.insert(ids.end(), local.begin(), local.end());
            groups.push_back(local.size());
            observed.push_back(cursor);
        }
        return py::make_tuple(
            py::array_t<int>(ids.size(), ids.data()), py::array_t<int>(groups.size(), groups.data()),
            py::array_t<float>({int(x.size()), 104}, x.empty() ? nullptr : x.front().data()),
            py::array_t<I>(observed.size(), observed.data()), mass);
    }
    py::tuple batch(Buffer<I> last, Buffer<I> cut) {
        auto end = last.unchecked<1>();
        auto before = cut.unchecked<1>();
        if (end.shape(0) != before.shape(0))
            throw invalid_argument("unaligned inputs");
        vector<int> ids, groups, local;
        vector<Features> x;
        vector<I> observed;
        x.reserve(96 * end.shape(0));
        for (int i = 0; i < end.shape(0); i++) {
            advance(before(i));
            local.clear();
            query(end(i), before(i), local, x);
            ids.insert(ids.end(), local.begin(), local.end());
            groups.push_back(local.size());
            observed.push_back(cursor);
        }
        return py::make_tuple(
            py::array_t<int>(ids.size(), ids.data()), py::array_t<int>(groups.size(), groups.data()),
            py::array_t<float>({int(x.size()), 104}, x.empty() ? nullptr : x.front().data()),
            py::array_t<I>(observed.size(), observed.data()));
    }
};
PYBIND11_MODULE(_global_stream, m) {
    py::class_<Stream>(m, "Stream")
        .def(py::init<Buffer<I>, Buffer<double>, Buffer<I>, int>())
        .def("field_batch", &Stream::field_batch)
        .def("batch", &Stream::batch);
}
