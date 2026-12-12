# Undirected path with zero-based column indices and row offsets.
.chain_csr <- function(n_s) {
  nbr <- lapply(seq_len(n_s), function(s)
    setdiff(c(s - 1L, s + 1L), c(0L, n_s + 1L)))
  nn <- lengths(nbr)
  list(adj_row_ptr = as.integer(c(0L, cumsum(nn))),
       adj_col_idx = as.integer(unlist(nbr)) - 1L,
       n_neighbors = nn, n_spatial_units = n_s)
}
