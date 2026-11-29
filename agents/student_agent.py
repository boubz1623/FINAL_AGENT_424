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

        if not mask & obs:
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

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self._calls = 0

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



        over, _, _ = _outcome(position, cfg)
        if over:
            return fallb
        
 
        if time.perf_counter() - start >= constants.STEP_TIME_LIMIT - 0.1:
            return fallb

        moves = _gen_moves( position, cfg)
        if not moves:
            return fallb
        candidate = _to_move( moves[0], cfg) 
        if candidate in offi:  
            return candidate  
  
        return fallb