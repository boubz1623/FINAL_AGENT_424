"""Student agent: edit ONLY this file."""

from agents.agent import Agent
from store import register_agent
from helpers import (LINES, Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time
from typing import NamedTuple

import constants


_MATE = 1_000_000
_INF = 2_000_000

_TT_CAPACITY = 100_000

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


class _Searcher:
    def __init__(self, config, max_player, deadline,line_table, table, history,   *, clock=time.perf_counter):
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



    def check(self):

        if self.clock() >= self.deadL:
            raise _SearchTimeout

    def visit(self):

        self.nodes += 1

        if self.nodes & 63 == 0:
            self.check()

    def evaluate(self, position):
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
        )
    
    def store(self, key, entry):
        if key not in self.table and len( self.table) >= _TT_CAPACITY:

            oldest = next(iter( self.table))

            self.table.pop(oldest) 

        self.table[key] = entry

    def ordered(self, position, depth, preferred= None ):
        moves =  _gen_moves(position, self.config )
        self.check()

        if preferred in moves :
            child = _apply_move(position, preferred, self.config)

            yield preferred, child 

        rest = []
        maxi = position.side == self.max_player
        score_children = depth>=3

        for  idx, move in enumerate(moves ):
            if (idx & 15) == 0:
                self.check()

            if move == preferred:
                continue


            child = _apply_move(position, move, self.config)
            if score_children: 
                over,  winner, _ = _outcome(child, self.config)

                if not over:
                    prio =self.evaluate(child)
                elif winner == 0:
                    prio = 0
                else:
                    prio = _MATE - child.ply
                    if winner != self.max_player:
                        prio = -prio

                if not maxi:
                    prio = -prio
            else:
                prio = self.history.get((position.side, *move), 0)

            rest.append(( prio, move, child) )

        rest.sort(key=lambda item: item[0], reverse=True)

        for _, move, child in rest:
            self.check()

            yield move, child

    def search(self, position, depth, alpha=-_INF, beta=_INF):

        self.visit()
        over, winner, _ = _outcome(position, self.config)

        if over:
            if winner == 0:
                return 0
 
            score = _MATE - position.ply 
 
            if winner == self.max_player:
                return score
            else:
                return -score
            
        
        if depth <= 0:
            return self.evaluate(position)
        
        key = self.key(position)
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
            val = self.search(child, depth - 1, alpha, beta)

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

        # best vs the window we were given: <= alpha0 is only an upper bound,
        # >= beta0 only a lower bound, anything in between is exact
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

        try:
            for dep in range( 1,  limit + 1):
 
                self.check() 
                best = -_INF 
                best_move = None  

                for move, child in  self.root_children(position, dep, prev_best):

                    val = self.search(child, dep - 1, best, _INF)
                    if best_move is None or val > best:
                        best = val
                        best_move = move


                if best_move is not None:

                    select = best_move

                    prev_best = best_move


                self.completed_depth = dep

        except _SearchTimeout:
            self.timed_out = True
            
        return select

    def root_children(self, position,  depth, prev_best):

        for move, child in self.ordered( position, depth , prev_best ):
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

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """

        start = time.perf_counter() 

        ply = 2 * self._calls + player - 1 
        self._calls += 1

        offi = get_valid_moves(board, reserves, player)  
        fallb = offi[0] 
        if not constants.ALLOW_MOVES or constants.WIN_LENGTH != 4: 
            return fallb 
        

        cfg = _make_config(board) 
        position =  _encode(board, reserves, player, ply) 

        for h_key in self._history:
            self._history[h_key] //= 2        

        over, _, _ = _outcome(position, cfg)
        if over: 
            return fallb 

        budget = max(0.0, constants.STEP_TIME_LIMIT - 0.1)
        deadline = start + budget


        search = _Searcher(cfg, player, deadline,  self._line_table, self._table, self._history)
        chosen = search.decide(position, _from_move(fallb, cfg))
        candidate = _to_move(chosen, cfg)


        if candidate in offi: 

            return candidate
        else:
            return fallb
