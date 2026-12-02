"""Student agent: edit ONLY this file."""

from agents.agent import Agent
from store import register_agent
from helpers import (LINES, Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time
import gc
from typing import NamedTuple

import constants


_MATE = 1_000_000
_INF = 2_000_000

_TT_CAPACITY = 100_000
_TACTICAL_PLIES = 2
_MEMO_CAP = 150_000
class _SearchTimeout(Exception):
    pass

class _Entry(NamedTuple): 
    depth: int
    score: int 
    flag: str
    move: object

 
class _Pos(NamedTuple): 

    masks: tuple[int, ...] 
    reserves: tuple[int, ...]
    side: int 
    ply: int


class _GameConfig(NamedTuple):
    board_size: int 
    num_sizes: int 
    full: int  
    obstacle: int 
    max_plies: int 
    lines:tuple[int, ...]



def _make_config(board):

    n = constants.BOARD_SIZE
    obs = 0

    for r in range(n):
        for c in range(n):

            if board[r, c, 0] == constants.OBSTACLE:

                c_idx = r * n + c
                c_bit = 1 << c_idx
                obs |= c_bit

    lines = []


    for cells in LINES[4]:


        mask = 0
        for r, c in cells:
            c_idx = r * n + c
            c_bit = 1 << c_idx
            mask |= c_bit

        if (mask & obs) == 0:
            lines.append(mask)



    return _GameConfig(n, constants.NUM_SIZES,  
        (1 << (n * n)) - 1, obs,  constants.MAX_PLIES,
        tuple(lines),
    )

def _encode(board, reserves, side, ply):
    
    masks = [0] * (2 * constants.NUM_SIZES)
    for r in range( constants.BOARD_SIZE): 
        for c in  range(constants.BOARD_SIZE): 
            c_idx  = r * constants.BOARD_SIZE + c 
            c_bit =  1  << c_idx

            
            for size in range(constants.NUM_SIZES):
                owner = int(board[r, c, size])

                if owner in  (constants.PLAYER_1, constants.PLAYER_2):
                    mask_idx =  (owner - 1) * constants.NUM_SIZES + size
                    masks[mask_idx] |= c_bit


    counts = []

    for p in (1, 2):
        for size in range(constants.NUM_SIZES):
            counts.append(int(reserves[p, size]))

    return _Pos(tuple(masks), tuple(counts), side, ply)


def _visible(position):
    #a,d small, b,e med, c,f large
    a, b, c, d, e, f = position.masks
    large = c | f
    medium = b | e

    return (

        a & ~(medium | large),
        b & ~large,
        c,

        d & ~(medium | large),
        e & ~large,
        f,
    )


def _dest(position, config):
    a, b, c, d, e, f = position.masks
    playable = config.full & ~config.obstacle

    return (
        playable & ~(a | b | c | d | e | f),        playable & ~(b | c | e | f),         playable & ~(c | f),
    )


def _cells(mask):
    while mask:

        bit = mask & -mask
        yield bit.bit_length() - 1

        mask ^= bit


def _gen_moves(position, config):

    dests = _dest(position, config )
    offset =  (position.side - 1)  * config.num_sizes 
    moves= []

    for size in range(config.num_sizes):

        if position.reserves[offset + size]: 

            for dest in _cells( dests[size] ): 
                moves.append(( None, dest, size))

    visible = _visible(position)
    srcs = visible[offset] | visible[offset + 1] |  visible[offset + 2]

    for src in _cells(srcs):
        bit = 1 << src

        for size in range(config.num_sizes):

            if  visible[ offset + size ] & bit:
                
                for dest in _cells(dests[size]):
                    moves.append((src, dest, size))
                break
    return moves


def _has_moves(position, config):  

    dests =  _dest(position, config) 
    offset = (position.side - 1) *  config.num_sizes 
    vis = _visible(position) 
   
    for size in range(config.num_sizes):
        if not dests[size]:
            continue
  
        idx = offset + size 
        if position.reserves[idx] >  0 or  vis[idx]:
            return True 

    return False 
  

def _to_move(move, config):
    src, dest, size = move

    if src is not None:

        src = divmod(src, config.board_size)

    dest = divmod(dest, config.board_size)

    return Move(src, dest, size)

def _from_move(move, config):
    src = None if move.src is None else move.src[0] * config.board_size + move.src[1]
    return (src, move.dest[0] * config.board_size + move.dest[1], move.size)


def _apply_move(position, move, config):
    src, dest, size = move

    idx = (position.side - 1) *  config.num_sizes + size
    masks= list(position.masks)
    counts =  position.reserves


    if src is None:
        reserve = list(counts) 
        reserve[idx] -= 1  
        counts = tuple(reserve)  
    else:
        src_bit = 1 << src
        masks[idx] &= ~src_bit 

    masks[idx] |= 1 << dest

    return _Pos( tuple(masks),  counts, 3 - position.side, position.ply + 1) 


def _winner(position, config, lines=None):
    vis = _visible(position)
    owners = (vis[0] | vis[1] | vis[2],    vis[3] | vis[4] | vis[5]) 

    if lines is None: 
        lines = config.lines 

    for p in (position.side,  3- position.side): 
        mask  = owners[p- 1]

        for line in lines : 
            if (mask & line)  == line:  
                return p 

    return 0


def _outcome(position, config, lines=None):
    winner = _winner(position, config, lines)

    if winner: 
        reason = "line" 
        if winner == position.side:
            reason = "revealed"
        return (True, winner, reason)
    
    if position.ply >=  config.max_plies:
        return  (True, 0, "ply_cap") 

    if not _has_moves(position, config): 
        return (True, 3 - position.side, "no_moves")
    

    return (False, 0, "")


def _pattern_score(pattern):
    # codes: 0 empty, 123 blue S/M/L, 456 brown S/M/L 

    
    blue = []
    brown = []

    for x in pattern: 

        if 1 <= x <= 3: 
            blue.append(x) 
        elif 4 <= x <= 6:
            brown.append(x - 3) 

    def strength(own, other):
        if 3 in other: 
            return 0 
 
        val = 0
        for x in own:
            val += (1, 2, 4)[x - 1]
 
        pen = 1 + 2 * other.count(1) + 4 * other.count(2) 
        return val * val //  pen

    return strength(blue, brown) - strength(brown, blue)



def _line_table():
    table = []

    for code in range(7 ** 4): 

        patt = []

        for _ in range(4):
            patt.append(code % 7)

            code //= 7

        table.append(_pattern_score(patt))

    return tuple(table)

def _win_scan(position, config, first_only):


    if position.ply >=  config.max_plies:
        return []

    vis = _visible(position)
    offset = (position.side -1) * 3
    enemy = 3 -offset 

    own = vis[offset] | vis[offset + 1] | vis[offset + 2]
    opp = vis[enemy] | vis[enemy + 1] |  vis[enemy + 2]
    lines =  config.lines

    targets = 0

    for line in lines:
        missing = line & ~own
        
        if missing and (missing & (missing - 1)) == 0:
            targets |= missing 

    if not targets:
        return []
    

    dests = _dest(position, config)
    wins = []

    for size in range(config.num_sizes):

        if not position.reserves[offset + size]:
            continue

        for dest in _cells(targets & dests[size]):
            bit = 1 << dest 
            after_opp= opp & ~bit
            after_own = own |  bit

            if any( (after_opp & line ) == line for line in lines):
                continue


            if any((after_own & line) == line for line in lines):
                wins.append((None, dest, size))


                if first_only:
                    return wins

    masks = position.masks
    for src in _cells(own):
        src_bit = 1 << src

        if vis[offset] & src_bit:
            size = 0
        elif vis[offset + 1] & src_bit:
            size = 1
        else:
            size = 2

        dmask = targets & dests[size]
        if not dmask:
            continue

        base_own = own & ~src_bit
        base_opp = opp


        for lower in range(size - 1, -1, -1):
            if masks[offset + lower] & src_bit:
                base_own |= src_bit
                break
            if masks[enemy + lower] & src_bit:
                base_opp |= src_bit
                break

        for dest in _cells(dmask):
            bit = 1 << dest
            after_opp = base_opp & ~bit
            after_own = base_own | bit

            if any((after_opp & line) == line for line in lines):
                continue

            if any((after_own & line) == line for line in lines):
                wins.append((src, dest, size))
                if first_only:
                    return wins

    return wins


def _has_winning_move(position, config):
    return bool(_win_scan(position, config, True))


def _winning_moves(position, config):
    return _win_scan(position, config, False)


def _placement_threat_line(position, config, wins=None):

    if wins is None:
        wins = _win_scan(position, config, False)

    for src, dest, _ in wins:

        if src is None:
            vis = _visible(position)
            offset = (position.side - 1) * 3
            own = vis[offset] | vis[offset + 1] | vis[offset + 2]

            bit = 1 << dest

            for line in config.lines:
                if line & ~own == bit:
                    return line

    return 0


_MOBILITY_WEIGHT = 4


def _mobility(position, config):
    vis = _visible(position) 
    dests = _dest(position, config) 
    masks = position.masks 
    medium = masks[1] | masks[4]
    values = []

    for offset in (0, 3):
        enemy = 3 - offset 
        opp = vis[enemy] | vis[enemy + 1] |  vis[enemy + 2]
 
        opp_s = masks[enemy] 
        opp_m = masks[enemy + 1]

        risk_m = vis[offset + 1] & opp_s
        under = opp_m | (opp_s &  ~medium) 

        risk_l =vis[offset + 2] & under
        risky = (0, risk_m, risk_l) 

        safe = 0

        for size, dest in enumerate(dests):
            if not dest:
                continue


            risk =risky[size] 
            srcs =  vis[offset + size]  & ~risk
            safe += srcs.bit_count()  * dest.bit_count()

            for src in _cells(risk):
                src_bit =  1 << src
                after_lift = opp | src_bit

                opts = dest
                for line in config.lines:
                    if (after_lift & line) == line:
                        opts &= line

                safe += opts.bit_count()


        values.append(safe) 

    return values[0] - values[1]


_GUARD_OWN = 0.065
_GUARD_SEARCH = 0.93  
_GUARD_END = 0.99 

_GUARD_MOVES = 4
_GUARD_MEMO = 200_000


class _GuardTimeout(Exception):
    pass


def _vcf(position, config, attacker, n, memo, deadline):

    if time.perf_counter() > deadline:
        raise _GuardTimeout

    if position.ply >= config.max_plies:  
        return False
    if _has_winning_move(position, config): 
        return True
    if n <= 1:
        return False

    key = (position, n)
    known = memo.get(key)
    if known is not None:
        return known

    result = _vcf_first_move(position, config, attacker, n, memo, deadline) is not None

    if len(memo) >= _GUARD_MEMO:
        memo.clear()
    memo[key] = result
    return result


def _vcf_first_move(position, config, attacker, n, memo,  deadline): 
    for move in _gen_moves(position, config):

        if time.perf_counter() > deadline: 
            raise _GuardTimeout

        child = _apply_move(position, move, config) 
        over, winner, _= _outcome(child, config)

        if over: 
            if winner == attacker:
                return move
            
            continue

        if not _has_winning_move(child._replace(side=attacker), config):
            continue

        all_lose = True

        for reply in _gen_moves(child, config):

            if time.perf_counter() > deadline:
                raise _GuardTimeout

            after = _apply_move(child, reply, config)
            over, winner, _ = _outcome(after, config)

            if over:
                if winner == attacker:
                    continue
                all_lose = False
                break

            if _has_winning_move(after, config):
                continue

            if not _vcf(after, config, attacker, n - 1, memo, deadline):
                all_lose = False
                break

        if all_lose:
            return move

    return None


def _guard_own_win(position, config, deadline):
    wins = _winning_moves(position, config)
    if wins:
        return wins[0]

    memo = {}
    try:
        for n in range(2, _GUARD_MOVES + 1):
            move = _vcf_first_move(position, config, position.side, n, memo, deadline)
            if move is not None:
                return move
    except _GuardTimeout:
        pass

    return None


def _guard_veto(position, config, selected, root_scores, deadline):
    opponent = 3 - position.side
    lost = -(_MATE - config.max_plies)

    ranked = []
    for m, v in root_scores.items():
        if m != selected and v > lost:
            ranked.append((v, m))

    ranked.sort(key=lambda item: -item[0])

    stats = {'guard_checked': 0, 'guard_vetoes': 0, 'guard_unknown': False}

    memo = {}

    candidates = [selected]
    for _, m in ranked:
        candidates.append(m)

    for move in candidates:
        child = _apply_move(position, move, config)
        over, winner, _ = _outcome(child, config)
        stats['guard_checked'] += 1

        if over:
             
            if winner !=  opponent:
                return move, stats
            stats['guard_vetoes']  += 1
            continue

        try:
            if not _vcf(child, config,  opponent, _GUARD_MOVES, memo, deadline):
                return move, stats 
        except _GuardTimeout: 
            
            stats['guard_unknown'] = True
            return move, stats

        stats['guard_vetoes'] +=1 

    return selected, stats


class _Searcher:
    def __init__(self, config, max_player, deadline,line_table, table, history,   *, clock=time.perf_counter,
                 tactical_plies=_TACTICAL_PLIES, use_cache=True, capacity=_TT_CAPACITY, eval_cache=None): 
        self.config = config 
        self.max_player = max_player 
        self.deadL= deadline 
        self.clock =  clock 
        self.nodes =  0 
        self.completed_depth = 0
        self.timed_out =  False
        self.line_table = line_table
        line_cells = []

        for line in config.lines:

            cells = tuple(_cells(line)) 
            line_cells.append(cells)

        self.line_cells = tuple(line_cells)

        self.table = table
        self.history = history
        self.cutoffs = 0
        self.cache_hits = 0

        self.tactical_plies = tactical_plies
        self.tactical_nodes = 0

        n = config.board_size ** 2
        self.n_cells = n

        through = []
        for cell in range(n):
            through.append(tuple(line for line in config.lines if (line >> cell) & 1))

        touched = []
        for src in range(n + 1):
            row = []
            for dest in range(n):
                if src == n:
                    row.append(through[dest])
                else:
                    extra = tuple(line for line in through[src] if not (line >> dest) & 1)
                    row.append(through[dest] + extra)
            touched.append(tuple(row))

        self.touched = tuple(touched)

        self.partial_used = False
        self.root_scores = {}
        self.proved_win = False

        self.use_cache = use_cache
        self.capacity = capacity

        self.outcome_cache = {}
        self.wins_cache ={}

        self.haswin_cache = {}


        if eval_cache is None:
            eval_cache ={}

        self.eval_cache = eval_cache 

    def check(self):

        if self.clock() >= self.deadL:
            raise _SearchTimeout

    def visit(self):

        self.nodes += 1

        if self.nodes & 63 == 0:
            self.check()

    def evaluate(self, position):
        val = self.eval_cache.get(position.masks)

        if val is None:
            val = self._evaluate(position ) 
 
            if len(self.eval_cache) < _MEMO_CAP:

                self.eval_cache[position.masks] = val

        return val

    def _evaluate(self, position):
        tops = [0] * (self.config.board_size ** 2)
        vis = _visible(position)

        for idx, mask in enumerate(vis):
            digit = idx + 1 
            for cell in _cells(mask): 
                tops [cell] = digit 
 
        l_score = 0 

        for cells in self.line_cells: 
            code=0
            place=1
            for cell in cells:
                digit = tops[cell]
                code += digit * place
                place *= 7

            l_score += self.line_table[code]

        mob = _mobility(position, self.config)
        score = l_score + _MOBILITY_WEIGHT * mob

        if score>100_000:
            score=100_000 
        elif score<-100_000: 
            score=-100_000 

        if self.max_player == 1:
            return score
        else:
            return -score

    def terminal(self, position, move=None):

        key = (position.masks, position.reserves, position.side,  position.ply)
        val = self.outcome_cache.get( key, False) 


        if val is not False:
            return val

        lines = None

        if move is not None:
            if move[0] is None:
                src = self.n_cells
            else:
                src = move[0]
            lines = self.touched[src][move[1]]

        over, winner, _ = _outcome(position, self.config, lines)

        if not over:
            val = None
        elif winner == 0:
            val = 0
        else:
            val = _MATE - position.ply
            if winner != self.max_player:

                val = -val

        if len(self.outcome_cache) < _MEMO_CAP:
            self.outcome_cache[key] = val

        return val

    def wins(self, position):
        key = (position.masks, position.reserves, position.side, position.ply)
        found = self.wins_cache.get(key)

        if found is None:

            found = tuple(_win_scan(position, self.config, False))
            if len(self.wins_cache) < _MEMO_CAP:
                self.wins_cache[key] = found

        return found

    def has_win(self, position):
        key = (position.masks, position.reserves, position.side, position.ply)
        found =self.haswin_cache.get(key) 

        if found is None:
            full = self.wins_cache.get(key)

            if full is not  None:
                found = bool(full) 
            else:
                found = _has_winning_move(position, self.config)

            if  len(self.haswin_cache) < _MEMO_CAP:
                self.haswin_cache[key] = found
 
        return found  


    def key(self, position):
        cfg = self.config 
        plies_left = cfg.max_plies - position.ply

        return (
            position.masks,
            position.reserves,
            cfg.obstacle,
            position.side,
            plies_left,
            self.max_player,
            self.tactical_plies,
        )
    
    def store(self, key, entry):
        if not self.use_cache or self.capacity <= 0:
            return

        if key not in self.table and len( self.table) >= self.capacity:

            oldest = next(iter( self.table))

            self.table.pop(oldest) 

        self.table[key] = entry

    def ordered(self, position, depth, preferred= None ):
        moves =  _gen_moves(position, self.config )
        self.check()

        wins = set(self.wins(position))

        for move in moves:
            if move in wins:
                yield move, _apply_move( position,  move, self.config)
 
        if preferred in moves and preferred not in wins:
            child = _apply_move( position, preferred, self.config)

            yield preferred, child  

        rest = []
        maxi = position.side == self.max_player
        score_children = depth>=3

        for  idx, move in enumerate(moves ):
            if (idx & 15) == 0:
                self.check()

            if move in wins or move == preferred:
                continue



            child = _apply_move(position, move, self.config)
            if score_children:  
                prio = self.terminal(child) 

                if prio is None:

                    prio = self.evaluate(child)

                if not maxi:
                    prio = -prio
            else:
                prio = self.history.get((position.side, *move), 0)

            rest.append(( prio, move, child) )

        rest.sort(key=lambda item: item[0], reverse=True)

        for _, move, child in rest:
            self.check()

            yield move, child


    def tactical(self, position, extra, alpha, beta, known=0):
 
        self.visit()
        self.tactical_nodes +=1
        cfg = self.config 

        if known < 1:
            terminal = self.terminal(position)
            if terminal is not None:
                return terminal

        if known < 2 and self.has_win(position):
            score = _MATE - position.ply - 1
            if position.side == self.max_player:
                return score
            return -score

        if extra <= 0: 
            return self.evaluate(position)  



        swapped = position._replace(side=3 -position.side)

        if position.ply + 2 > cfg.max_plies:
            return self.evaluate(position)

        swapped_wins = self.wins(swapped) 
        if not swapped_wins:
            return self.evaluate(position) 

        maxi = (position.side  == self.max_player)
        best = -_INF if maxi else  _INF
        defences = [] 
        losing = [] 

        slow_loss = _MATE -position.ply - 2
        if maxi:
            slow_loss =  -slow_loss


        threat = _placement_threat_line(swapped, cfg, swapped_wins)

        for move in _gen_moves(position, cfg):
            self.check()
            src = move[0] 
            dest = move[1] 

            misses = threat and not (threat >> dest) & 1 and (src is None or not (threat >> src) & 1)
            if misses:
                if src is None:

                    losing.append(slow_loss)
                    continue

                child = _apply_move(position, move, cfg)
                terminal = self.terminal(child, move)

                if terminal is None:
                    losing.append(slow_loss)
                elif terminal == 0 or (terminal > 0) == maxi:
                    defences.append((child, terminal))
                else:
                    losing.append(terminal)
                continue

            child = _apply_move(position, move, cfg)
            terminal = self.terminal(child, move)

            if terminal is not None:
                if terminal == 0 or (terminal > 0) == maxi:
                    defences.append((child, terminal))
                else:
                    losing.append(terminal)

            elif self.has_win(child):
                loss = _MATE - child.ply - 1
                if maxi:
                    loss = -loss
                losing.append(loss)


            else:
                defences.append((child, None))

        if not defences:
            if maxi:
                return max(losing)
            return min(losing)

        if losing:

            if maxi:
                best = max(losing)  
            else: 
                best = min(losing) 

        for child, terminal in defences:
            self.check()

            if terminal is not  None:
                val = terminal
            else:
                val = self.tactical(child, extra - 1, alpha, beta, 2)

            if maxi:
                best = max(best, val)
                alpha = max(alpha, best)
            else:
                best = min(best, val) 
                beta = min(beta, best) 

            if alpha >= beta:
                self.cutoffs += 1
                break 

        return best

    def search(self, position, depth, alpha=-_INF, beta=_INF, last_move=None):

        self.visit()
        terminal = self.terminal(position, last_move)

        if terminal is not None:
            return terminal
            
        
        if depth <= 0:
            if self.tactical_plies < 0:

                return self.evaluate(position)
            return self.tactical( position, self.tactical_plies, alpha, beta, 1) 
        
        key = self.key(position)
        entry = None

        if self.use_cache:
            entry = self.table.get(key)

        preferred = None

        if entry is not None:
            preferred = entry.move

            if entry.depth == depth:
                if entry.flag == "EXACT":
                    hit = True
                elif entry.flag == "LOWER":
                    hit = entry.score >= beta
                elif entry.flag == "UPPER":
                    hit = entry.score <= alpha
                else:
                    hit = False

                if hit:
                    self.cache_hits += 1
                    return entry.score


        alpha0 = alpha
        beta0 = beta


        maxi  = (position.side == self.max_player)
        best = -_INF if maxi else _INF

        best_move = None

        for move, child in self.ordered(position, depth, preferred):
            val = self.search(child, depth - 1, alpha, beta, move)

            if maxi:
                if best_move is None or val > best:
                    best = val
                    best_move = move
                alpha = max(alpha, best)
            else:
                if best_move is None or val < best:
                    best = val
                    best_move = move
                beta = min(beta, best)


            if alpha >= beta:
                self.cutoffs += 1

                h_key = (position.side, *move)
                prev = self.history.get(h_key, 0)
                bonus = depth * depth
                self.history[h_key] = min(65535, prev + bonus)
                break


        if best <= alpha0:
            flag = 'UPPER'
        elif best >= beta0:
            flag = 'LOWER'
        else:
            flag = 'EXACT'
        self.store(key, _Entry(depth, best, flag, best_move))
        return best            

    def decide(self, position, fallback, max_depth=None):
        select = fallback
        prev_best = fallback 


        if not max_depth: 
            max_depth = self.config.max_plies

        left = self.config.max_plies - position.ply
        limit = min( left, max_depth) 

        self.root_scores = {}
        self.proved_win = False 
        scores = {} 


        try:
            for dep in range( 1,  limit + 1):
 
                self.check() 
                best = -_INF 
                best_move = prev_best
                first_done = False
                scores = {}

                for move, child in  self.root_children(position, dep, prev_best):
                    self.check()
                    val = self.search(child, dep - 1, best, _INF)
                    scores[move] = val

                    if not first_done or val > best:
                        best = val
                        best_move = move

                        if first_done:

                            select = move 
                            self.partial_used = True 

                    first_done = True

                    if best >= _MATE - self.config.max_plies:


                        self.proved_win = True
                        return best_move


                select = best_move
                prev_best = best_move

                self.completed_depth = dep
                self.partial_used = False
                self.root_scores = scores

        except _SearchTimeout: 
            self.timed_out = True

            if not self.root_scores:  
                self.root_scores = scores
           
        return select

    def root_children(self, position,  depth, prev_best):
        if prev_best in _gen_moves(position, self.config):

            yield prev_best,  _apply_move(position, prev_best,  self.config)

        for move, child in self.ordered( position, depth , prev_best ):

            if move != prev_best:
                yield move, child 
@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self._calls = 0
        self._line_table = _line_table()

        self._table = {}
        self._history = {}
        self.last_stats = {}

        self._eval_cache = {}
        self._eval_owner = None
        self._last_searcher = None

    def _eval_cache_for(self, cfg, player): 

        if self._eval_owner !=(cfg, player) or len(self._eval_cache) >= _MEMO_CAP:
            self._eval_cache ={}
            self._eval_owner = (cfg, player)

        return self._eval_cache

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """

        start = time.perf_counter() 

        self._last_searcher = None

        gc.freeze()

        ply = 2 * self._calls + player - 1 
        self._calls += 1

        offi = get_valid_moves(board, reserves, player)  
        fallb = offi[0] 
        if not constants.ALLOW_MOVES or constants.WIN_LENGTH != 4: 
            self.last_stats = {'fallback': True, 'reason': 'optional_rules', 'elapsed_s': time.perf_counter() - start}
            return fallb 
        

        cfg = _make_config(board) 
        position =  _encode(board, reserves, player, ply) 

        for h_key in self._history:
            self._history[h_key] //= 2        

        budget = min(1.9, max(0, constants.STEP_TIME_LIMIT - 0.1))

        over, _, _ = _outcome(position, cfg)
        if not over:
            own = _guard_own_win(position, cfg, start + _GUARD_OWN * budget)

            if own is not None:
                result = _to_move(own, cfg)

                if result in offi:
                    self.last_stats = {'guard_own_win': True, 'completed_depth': 0,
                                       'nodes': 0, 'tactical_nodes': 0, 'cutoffs': 0, 'cache_hits': 0,
                                       'timeout': False, 'partial_used': False, 'fallback': False,
                                       'table_entries': len(self._table), 'elapsed_s': time.perf_counter() - start}
                    return result

        deadline = start + _GUARD_SEARCH * budget


        search = _Searcher(cfg, player, deadline,  self._line_table, self._table, self._history, eval_cache=self._eval_cache_for(cfg, player))
        
        chosen = search.decide(position, _from_move(fallb, cfg))
        self._last_searcher = search

        guard = {'guard_checked': 0, 'guard_vetoes': 0, 'guard_unknown': False}
        guard_start = time.perf_counter()

        if not search.proved_win:
            chosen, guard = _guard_veto(position, cfg, chosen, search.root_scores, start + _GUARD_END * budget)

        guard['guard_s'] = time.perf_counter() - guard_start

        candidate = _to_move(chosen, cfg)
        if candidate not in offi:
            candidate = fallb

        self.last_stats = {'completed_depth': search.completed_depth, 'nodes': search.nodes,
                           'tactical_nodes': search.tactical_nodes, 'cutoffs': search.cutoffs,
                           'cache_hits': search.cache_hits, 'timeout': search.timed_out,
                           'partial_used': search.partial_used,
                           'fallback': search.completed_depth == 0 and candidate == fallb,
                           'table_entries': len(self._table), 'elapsed_s': time.perf_counter() - start, **guard}
        return candidate
