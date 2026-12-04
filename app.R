#
# This is a Shiny web application. You can run the application by clicking
# the 'Run App' button above.
#
# Find out more about building applications with Shiny here:
#
#    http://shiny.rstudio.com/
#

library(shiny)
library(shinydashboard)
library(readr)
library(ggplot2)
library(dplyr)
library(glue)
library(leaflet)
library(lubridate)
library(plotly)
library(Matrix)
library(irlba)
library(rsconnect)


# ////////////////////////////////////////////////////////////////////////////
# Setup
# ////////////////////////////////////////////////////////////////////////////
train_one <- read_csv("data/train1.csv")
train_two <- read_csv("data/train2.csv")

check_columns <- function(df, needed, source_name) {
  missing <- setdiff(needed, names(df))
  if (length(missing)) {
    stop(source_name, " is missing expected column(s): ",
         paste(sprintf("'%s'", missing), collapse = ", "),
         ". Found: ", paste(names(df), collapse = ", "), ".")
  }
}

finish_headlines <- function(headline, label, source_name) {
  headline <- trimws(as.character(headline))
  keep <- !is.na(headline) & nzchar(headline)
  data.frame(
    headline = headline[keep],
    label = label[keep],
    source = source_name,
    stringsAsFactors = FALSE
  )
}

# train1.csv: 'headline' text, 'clickbait' coded 0 (not clickbait) / 1 (clickbait)
read_train_one <- function(path, source_name = "train1.csv") {
  if (is.null(path) || !file.exists(path)) return(NULL)
  dat <- readr::read_csv(path, show_col_types = FALSE)
  check_columns(dat, c("headline", "clickbait"), source_name)
  label <- ifelse(dat$clickbait == 1, "clickbait", "news")
  finish_headlines(dat$headline, label, source_name)
}

# train2.csv: 'title' text, 'label' coded "news" / "clickbait"
read_train_two <- function(path, source_name = "train2.csv") {
  if (is.null(path) || !file.exists(path)) return(NULL)
  dat <- readr::read_csv(path, show_col_types = FALSE)
  check_columns(dat, c("title", "label"), source_name)
  label <- tolower(trimws(as.character(dat$label)))
  finish_headlines(dat$title, label, source_name)
}

load_data_folder <- function() {
  p1 <- file.path("data", "train1.csv")
  p2 <- file.path("data", "train2.csv")
  if (!file.exists(p1) && !file.exists(p2)) {
    stop("Could not find data/train1.csv or data/train2.csv.")
  }
  pieces <- Filter(Negate(is.null), list(
    read_train_one(p1, "train1.csv"),
    read_train_two(p2, "train2.csv")
  ))
  do.call(rbind, pieces)
}

# Text vectorization -------------------------------------------------------
make_tfidf <- function(headlines, max_terms = 2500L, min_df = 3L) {
  clean <- tolower(headlines)
  clean <- gsub("https?://\\S+|www\\.\\S+", " ", clean)
  clean <- gsub("[0-9]+", " numtok ", clean)
  clean <- gsub("\\?", " qmark ", clean)
  clean <- gsub("[^a-z]+", " ", clean)
  tokens <- strsplit(trimws(clean), "\\s+")
  tokens <- lapply(tokens, function(x) x[nchar(x) >= 2L | x %in% c("a", "i")])
  
  vocab_counts <- table(unlist(tokens, use.names = FALSE))
  if (!length(vocab_counts)) stop("No usable words were found in the headlines.")
  keep_terms <- vocab_counts[vocab_counts >= min_df]
  if (length(keep_terms) < 2L) keep_terms <- vocab_counts   # tiny datasets
  keep_terms <- sort(keep_terms, decreasing = TRUE)
  vocab <- names(keep_terms)[seq_len(min(max_terms, length(keep_terms)))]
  term_index <- setNames(seq_along(vocab), vocab)
  
  ii <- integer(0); jj <- integer(0); xx <- numeric(0)
  for (i in seq_along(tokens)) {
    ids <- unname(term_index[tokens[[i]]])
    ids <- ids[!is.na(ids)]
    if (length(ids)) {
      counts <- table(ids)
      ii <- c(ii, rep.int(i, length(counts)))
      jj <- c(jj, as.integer(names(counts)))
      xx <- c(xx, 1 + log(as.numeric(counts)))   # sublinear term frequency
    }
  }
  dtm <- Matrix::sparseMatrix(
    i = ii, j = jj, x = xx,
    dims = c(length(headlines), length(vocab)),
    dimnames = list(NULL, vocab)
  )
  df <- Matrix::colSums(dtm > 0)
  idf <- log(1 + nrow(dtm) / (1 + df))
  tf <- dtm %*% Matrix::Diagonal(x = idf)
  row_norms <- sqrt(Matrix::rowSums(tf^2))
  row_norms[row_norms == 0] <- 1
  Matrix::Diagonal(x = 1 / row_norms) %*% tf
}

style_features <- function(headlines) {
  words <- strsplit(headlines, "\\s+")
  cbind(
    starts_with_number = as.numeric(grepl("^[0-9]", headlines)),
    has_question_mark  = as.numeric(grepl("\\?", headlines)),
    capitalized_share  = vapply(words, function(w) mean(grepl("^[A-Z]", w)), numeric(1))
  )
}

make_embedding <- function(tfidf, headlines, dimensions = 8L, style_weight = 0.5) {
  n <- nrow(tfidf)
  p <- ncol(tfidf)
  if (n < 3L || p < 2L) stop("At least 3 headlines and 2 terms are needed.")
  rank <- min(as.integer(dimensions), n - 1L, p - 1L)
  if (rank < 2L) stop("Not enough variation in the text to create clusters.")
  sv <- irlba::irlba(tfidf, nv = rank, nu = rank, maxit = 1000,
                     scale = FALSE, shift = FALSE)
  coords <- sweep(sv$u, 2, sv$d, `*`)
  norms <- sqrt(rowSums(coords^2))
  norms[norms == 0] <- 1
  coords <- coords / norms
  coords[!is.finite(coords)] <- 0
  
  style <- scale(style_features(headlines))
  style[!is.finite(style)] <- 0
  coords <- cbind(coords, style_weight * style / sqrt(ncol(style)))
  as.matrix(coords)
}

make_layout <- function(embedding) {
  pc <- prcomp(embedding, center = TRUE, scale. = FALSE, rank. = 2)
  list(xy = pc$x[, 1:2, drop = FALSE], axis = "Principal direction")
}

kmeans_init <- function(x, k) {
  n <- nrow(x)
  sq_dist <- function(i) rowSums(sweep(x, 2, x[i, ], "-")^2)
  chosen <- integer(k)
  chosen[1] <- sample.int(n, 1)
  d2 <- sq_dist(chosen[1])
  if (k > 1L) for (j in 2:k) {
    chosen[j] <- if (sum(d2) > 0) sample.int(n, 1, prob = d2) else sample.int(n, 1)
    d2 <- pmin(d2, sq_dist(chosen[j]))
  }
  x[chosen, , drop = FALSE]
}

kmeans_best_init <- function(x, k, n_init = 10L, pre_iter = 25L) {
  best <- NULL
  for (s in seq_len(n_init)) {
    start <- kmeans_init(x, k)
    cen <- start
    for (i in seq_len(pre_iter)) {
      step <- kmeans_step(x, cen)
      if (isTRUE(all.equal(step$centers, cen))) break
      cen <- step$centers
    }
    final <- kmeans_step(x, cen)
    wss <- sum((x - final$centers[final$assignments, , drop = FALSE])^2)
    if (is.null(best) || wss < best$wss) best <- list(centers = start, wss = wss)
  }
  best$centers
}

kmeans_step <- function(x, centers) {
  distances <- vapply(seq_len(nrow(centers)), function(k) {
    rowSums((x - matrix(centers[k, ], nrow(x), ncol(x), byrow = TRUE))^2)
  }, numeric(nrow(x)))
  if (is.null(dim(distances))) distances <- matrix(distances, ncol = 1)
  assignments <- max.col(-distances, ties.method = "first")
  new_centers <- centers
  for (k in seq_len(nrow(centers))) {
    members <- x[assignments == k, , drop = FALSE]
    if (nrow(members)) {
      new_centers[k, ] <- colMeans(members)
    } else {
      nearest <- distances[cbind(seq_len(nrow(x)), assignments)]
      new_centers[k, ] <- x[which.max(nearest), ]
    }
  }
  list(assignments = assignments, centers = new_centers)
}
# ////////////////////////////////////////////////////////////////////////////
# UI
# ////////////////////////////////////////////////////////////////////////////
ui <- fluidPage(
  titlePanel("News Headline Clustering"),
  sidebarLayout(
    sidebarPanel(
      h4("1. Dataset"),
      textOutput("data_summary"),
      helpText("Headlines sourced from the dataset https://www.kaggle.com/datasets/vikassingh1996/news-clickbait-dataset."),
      hr(),
      h4("2. Configure K-means"),
      sliderInput("clusters", "Number of clusters (K)",
                  min = 2, max = 12, value = 5, step = 1),
      sliderInput("epochs", "Maximum iterations (epochs)",
                  min = 1, max = 50, value = 15, step = 1),
      sliderInput("sample_size", "Headlines to cluster",
                  min = 500, max = 10000, value = 3000, step = 500),
      helpText("A random sample keeps the interactive visualization responsive. The sample is capped by the number of available headlines."),
      actionButton("start", "Start clustering", class = "btn-primary"),
      actionButton("reset", "Reset"),
      hr(),
      strong("Progress"),
      textOutput("status"),
      uiOutput("progress_ui"),
      width = 3
    ),
    mainPanel(
      h3("Cluster map"),
      p("Each dot is a headline, placed on a 2-D map so that headlines with similar wording sit close together (the clustering itself uses the full text features, not just these two axes). Hover over a dot to read the full headline. During training, colors and centroids (X) update after every K-means iteration."),
      plotlyOutput("cluster_plot", height = "650px"),
      fluidRow(
        column(6, h4("Cluster sizes"), tableOutput("cluster_sizes")),
        column(6, h4("Iteration details"), verbatimTextOutput("iteration_info"))
      ),
      h4("Headlines in the selected cluster"),
      selectInput("cluster_filter", "Show cluster", choices = c("All" = "all")),
      tableOutput("headline_table")
    )
  )
)
# ////////////////////////////////////////////////////////////////////////////
# Server
# ////////////////////////////////////////////////////////////////////////////
server <- function(input, output, session) {
  state <- reactiveValues(
    data = NULL, x = NULL, plot_x = NULL, centers = NULL,
    axis_name = "Principal direction",
    assignments = NULL, iteration = 0L, running = FALSE,
    finished = FALSE, converged = FALSE, error = NULL, sampled_data = NULL,
    inertia = NA_real_, history = numeric(0)
  )
  
  tryCatch({
    dat <- load_data_folder()
    dat <- dat[!duplicated(dat$headline), , drop = FALSE]
    if (nrow(dat) < 3) stop("The dataset must contain at least 3 unique headlines.")
    state$data <- dat
  }, error = function(e) state$error <- conditionMessage(e))
  
  observeEvent(input$reset, {
    state$running <- FALSE
    state$finished <- FALSE
    state$converged <- FALSE
    state$iteration <- 0L
    state$x <- NULL
    state$plot_x <- NULL
    state$assignments <- NULL
    state$centers <- NULL
    state$history <- numeric(0)
    state$error <- NULL
  })
  
  observeEvent(input$start, {
    state$error <- NULL
    req(state$data)
    state$running <- FALSE
    state$finished <- FALSE
    state$converged <- FALSE
    state$iteration <- 0L
    tryCatch({
      n <- min(nrow(state$data), input$sample_size)
      set.seed(42)
      idx <- sample(seq_len(nrow(state$data)), n)
      dat <- state$data[idx, , drop = FALSE]
      withProgress(message = "Preparing headline features", value = 0.2, {
        tfidf <- make_tfidf(dat$headline)
        incProgress(0.35, detail = "Reducing text dimensions with truncated SVD")
        embedding <- make_embedding(tfidf, dat$headline)
      })
      k <- input$clusters
      if (n < k) stop("The sample contains fewer headlines than clusters.")
      centers <- kmeans_best_init(embedding, k)
      withProgress(message = "Building 2-D map", value = 0.8, {
        layout <- make_layout(embedding)
      })
      state$plot_x <- layout$xy
      state$axis_name <- layout$axis
      state$sampled_data <- dat
      state$x <- embedding
      state$centers <- centers
      state$assignments <- rep(NA_integer_, nrow(embedding))
      state$inertia <- NA_real_
      state$history <- numeric(0)
      state$running <- TRUE
    }, error = function(e) {
      state$error <- conditionMessage(e)
      state$running <- FALSE
    })
  })
  
  # Run exactly one Lloyd iteration per timer tick so the chart visibly changes.
  # IMPORTANT: the body is wrapped in isolate(). Without it, this observer
  # reads and writes the same reactive values, so every write re-triggers it
  # immediately and all iterations finish in one burst, before the browser
  # has a chance to draw any of them. With isolate(), only the timer drives it.
  observe({
    invalidateLater(1000, session)
    isolate({
      if (isTRUE(state$running) && !is.null(state$x)) {
        previous <- state$assignments
        result <- tryCatch(
          kmeans_step(state$x, state$centers),
          error = function(e) {
            state$error <- conditionMessage(e)
            state$running <- FALSE
            NULL
          }
        )
        if (!is.null(result)) {
          state$assignments <- result$assignments
          state$centers <- result$centers
          state$iteration <- state$iteration + 1L
          residual <- state$x - result$centers[result$assignments, , drop = FALSE]
          state$inertia <- sum(residual^2)
          state$history <- c(state$history, state$inertia)
          converged <- !anyNA(previous) && identical(previous, result$assignments)
          if (converged || state$iteration >= input$epochs) {
            state$running <- FALSE
            state$finished <- TRUE
            state$converged <- converged
          }
        }
      }
    })
  })
  
  output$status <- renderText({
    if (!is.null(state$error)) return(paste("Error:", state$error))
    if (is.null(state$data)) return("Dataset not loaded.")
    if (isTRUE(state$running)) return(paste("Training — iteration", state$iteration))
    if (isTRUE(state$finished)) {
      return(paste0("Finished after ", state$iteration, " iterations",
                    if (isTRUE(state$converged)) " (converged)." else "."))
    }
    if (!is.null(state$x)) return("Ready. Press Start clustering to run again.")
    "Dataset loaded. Configure K and epochs, then press Start clustering."
  })
  
  output$progress_ui <- renderUI({
    if (is.null(state$x)) return(NULL)
    pct <- if (isTRUE(state$converged)) 100 else
      if (input$epochs > 0) min(100, 100 * state$iteration / input$epochs) else 0
    tags$div(
      style = "background:#e9ecef;border-radius:5px;height:18px;overflow:hidden;",
      tags$div(style = paste0("width:", pct,
                              "%;background:#2878b5;height:18px;"),
               title = paste0(round(pct), "%"))
    )
  })
  
  output$data_summary <- renderText({
    if (is.null(state$data)) return("")
    n_click <- sum(state$data$label == "clickbait", na.rm = TRUE)
    paste0(nrow(state$data), " unique headlines loaded (",
           n_click, " clickbait, ", nrow(state$data) - n_click, " news).")
  })
  
  output$cluster_plot <- renderPlotly({
    req(state$plot_x, state$assignments, state$centers)
    validate(need(!all(is.na(state$assignments)), "Waiting for first K-means iteration..."))
    k <- nrow(state$centers)
    cluster_levels <- as.character(seq_len(k))
    palette <- setNames(grDevices::hcl.colors(k, "Dark 3"), cluster_levels)
    
    plot_dat <- data.frame(
      x = state$plot_x[, 1],
      y = state$plot_x[, 2],
      cluster = factor(state$assignments, levels = seq_len(k), labels = cluster_levels),
      stringsAsFactors = FALSE
    )
    plot_dat$hover <- paste0(
      "<b>Headline:</b> ", htmltools::htmlEscape(state$sampled_data$headline),
      "<br><b>Cluster:</b> ", plot_dat$cluster,
      "<br><b>Label:</b> ", state$sampled_data$label,
      "<br><b>File:</b> ", state$sampled_data$source
    )
    # Centroid marker = average map position of the headlines currently in the
    # cluster, so it moves as assignments change.
    centers_2d <- t(vapply(seq_len(k), function(j) {
      m <- state$assignments == j
      if (any(m)) colMeans(state$plot_x[m, , drop = FALSE]) else c(NA_real_, NA_real_)
    }, numeric(2)))
    center_dat <- data.frame(
      x = centers_2d[, 1], y = centers_2d[, 2],
      hover = paste0("<b>Centroid of cluster ", seq_len(k), "</b>")
    )
    
    # Fixed axis ranges so the view does not jump between iterations.
    pad <- function(r) r + c(-1, 1) * 0.05 * diff(r)
    xr <- pad(range(state$plot_x[, 1])); yr <- pad(range(state$plot_x[, 2]))
    
    subtitle <- if (isTRUE(state$running)) "Assignments are updating…" else
      if (isTRUE(state$finished)) "Clustering complete" else "Current cluster assignments"
    
    plot_ly() %>%
      add_trace(
        data = plot_dat, x = ~x, y = ~y, color = ~cluster, colors = palette,
        type = "scattergl", mode = "markers", text = ~hover, hoverinfo = "text",
        marker = list(size = 6, opacity = 0.7)
      ) %>%
      add_trace(
        data = center_dat, x = ~x, y = ~y, type = "scattergl", mode = "markers",
        text = ~hover, hoverinfo = "text", name = "Centroids", inherit = FALSE,
        marker = list(symbol = "x", size = 14, color = "black",
                      line = list(color = "black", width = 3))
      ) %>%
      layout(
        title = list(text = paste0("K-means headline clusters — iteration ",
                                   state$iteration, "<br><sup>", subtitle, "</sup>")),
        xaxis = list(title = paste(state$axis_name, "1"), range = xr, zeroline = FALSE),
        yaxis = list(title = paste(state$axis_name, "2"), range = yr, zeroline = FALSE),
        legend = list(title = list(text = "Cluster")),
        hoverlabel = list(align = "left")
      )
  })
  
  output$cluster_sizes <- renderTable({
    req(state$assignments, state$sampled_data, state$centers)
    k <- nrow(state$centers)
    counts <- tabulate(state$assignments, nbins = k)
    is_click <- state$sampled_data$label == "clickbait"
    click_counts <- tabulate(state$assignments[is_click], nbins = k)
    data.frame(
      Cluster = paste("Cluster", seq_along(counts)),
      Headlines = counts,
      Percentage = sprintf("%.1f%%", 100 * counts / sum(counts)),
      Clickbait = ifelse(counts > 0,
                         sprintf("%.1f%%", 100 * click_counts / pmax(counts, 1)),
                         "-")
    )
  }, striped = TRUE, bordered = TRUE, spacing = "s")
  
  output$iteration_info <- renderText({
    if (is.null(state$x)) return("No clustering run yet.")
    paste0(
      "Iteration: ", state$iteration, " / ", input$epochs, "\n",
      "Clusters: ", nrow(state$centers), "\n",
      "Headlines: ", nrow(state$x), "\n",
      "Within-cluster sum of squares: ",
      if (is.finite(state$inertia)) format(round(state$inertia, 3), big.mark = ",")
      else "not calculated"
    )
  })
  
  observeEvent(input$clusters, {
    cluster_choices <- setNames(
      as.character(seq_len(input$clusters)),
      paste("Cluster", seq_len(input$clusters))
    )
    updateSelectInput(session, "cluster_filter",
                      choices = c("All" = "all", cluster_choices),
                      selected = "all")
  })
  
  output$headline_table <- renderTable({
    req(state$sampled_data, state$assignments)
    dat <- data.frame(
      Cluster = state$assignments,
      Headline = state$sampled_data$headline,
      Label = state$sampled_data$label,
      Source = state$sampled_data$source,
      stringsAsFactors = FALSE
    )
    if (!identical(input$cluster_filter, "all")) {
      dat <- dat[dat$Cluster == as.integer(input$cluster_filter), , drop = FALSE]
    }
    head(dat, 100)
  }, striped = TRUE, bordered = TRUE, hover = TRUE, spacing = "xs")
}
# ////////////////////////////////////////////////////////////////////////////
# Run the app
# ////////////////////////////////////////////////////////////////////////////
shinyApp(ui = ui, server = server)